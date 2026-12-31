// SPDX-License-Identifier: Apache-2.0
// Adapted from CellShard (9f0a57f) for arrayviews.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace arrayviews {

// A borrowed gather overrides the stride. A zero step repeats one position.
// Keep positions stable through every selection and lookup that borrows them.
struct Selection {
    size_t count = 0, first = 0, step = 1;
    bool reverse = false;
    const size_t *positions = nullptr;

    // Map a valid ordinal into the source axis.
    constexpr size_t index(size_t i) const noexcept {
        return positions ? positions[i] : reverse ? first-i*step : first+i*step;
    }
};

// Check bounds without forming the last (possibly overflowing) position.
[[nodiscard]] inline bool selection_fits(Selection s, size_t extent) noexcept {
    if (!s.count) return true;
    if (s.positions) {
        if (s.count > PTRDIFF_MAX/sizeof(size_t)) return false;
        for (size_t i = 0; i < s.count; ++i)
            if (s.positions[i] >= extent) return false;
        return true;
    }
    if (s.first >= extent) return false;
    return !s.step || s.count-1 <= (s.reverse ? s.first : extent-1-s.first)/s.step;
}

// Compose a validated parent with a selection in its coordinate system.
// A gather needs child.count disjoint scratch words borrowed by the result.
// Affine compositions need no scratch. Leave out unchanged on failure.
[[nodiscard]] inline bool compose_selection(Selection parent, Selection child, size_t *work,
                                            size_t capacity, Selection *out) noexcept {
    if (!out || !selection_fits(child,parent.count)) return false;
    if (!child.count) *out = {};
    else if (parent.positions || child.positions) {
        if (!work || capacity < child.count || child.count > PTRDIFF_MAX/sizeof(size_t)) return false;
        for (size_t i = 0; i < child.count; ++i) work[i] = parent.index(child.index(i));
        *out = {child.count,0,1,false,work};
    } else {
        size_t step = 1;
        if (child.count > 1 && __builtin_mul_overflow(child.step,parent.step,&step)) return false;
        *out = {child.count,parent.index(child.first),step,child.reverse != parent.reverse};
    }
    return true;
}

// First entry with coordinate >= key in a sorted segment [first,end).
template<class Read>
size_t lower_index(size_t first, size_t end, size_t key, Read read) noexcept {
    while (first < end) {
        const size_t mid = first+(end-first)/2;
        if (size_t(read(mid)) < key) first = mid+1;
        else end = mid;
    }
    return first;
}

namespace selection_detail {

// Project a nonempty prefix of complete groups of four. Keep scalar
// requests out of this multi-probe loop.
template<class Read, class Panel, class Emit>
bool project_groups(size_t first, size_t end, Read read, size_t count, Panel panel, Emit &emit) {
    // For ordered requests, bound a linear merge to 16 entries per key.
    bool ordered = (end-first)/16 < count;
    if (ordered) for (size_t j = 1; j < count; ++j)
        if (panel(j) < panel(j-1)) {
            ordered = false;
            break;
        }
    if (ordered) {
        size_t k = first;
        for (size_t j = 0; j < count; ++j) {
            const size_t key = panel(j);
            while (k < end && size_t(read(k)) < key) ++k;
            if (k == end) break;
            if (size_t(read(k)) == key && !emit(j,k)) return false;
        }
        return true;
    }
    // Independent probes hide dependent index loads. Use the same probe
    // distance on both outcomes, keeping the longer half for odd lengths.
    for (size_t j = 0; j < count; j += 4) {
        size_t k[4]{first,first,first,first};
        size_t key[4];
        for (size_t t = 0; t < 4; ++t) key[t] = panel(j+t);
        for (size_t n = end-first; n > 1; n -= n/2) {
            const size_t half = n/2;
            for (size_t t = 0; t < 4; ++t)
                k[t] += size_t(read(k[t]+half-1)) < key[t] ? half : 0;
        }
        for (size_t t = 0; t < 4; ++t)
            if (size_t(read(k[t])) == key[t] && !emit(j+t,k[t])) return false;
    }
    return true;
}

} // namespace selection_detail

// Visit a panel of a canonical segment in request order. Each repeated
// request gets its own output index. Return false when emit stops the scan.
template<class Read, class Panel, class Emit>
bool project_sorted(size_t first, size_t end, Read read, size_t count, Panel panel, Emit &&emit) {
    if (first == end) return true;
    const size_t grouped = count-count%4;
    if (grouped && !selection_detail::project_groups(first,end,read,grouped,panel,emit)) return false;
    for (size_t j = grouped; j < count; ++j) {
        const size_t key = panel(j);
        // A canonical segment has at most key+1 coordinates through key.
        const size_t stop = key < end-first ? first+key+1 : end;
        const size_t k = lower_index(first,stop,key,read);
        if (k < stop && size_t(read(k)) == key && !emit(j,k)) return false;
    }
    return true;
}

namespace selection_detail {

// Use the high bits of a multiplicative hash so strided positions spread
// across the table too. Two shifts keep the one-bucket case well defined.
inline size_t bucket(size_t key, size_t count) noexcept {
    return (uint64_t(key)*UINT64_C(0x9e3779b97f4a7c15) >> 1) >> __builtin_clzll(count);
}

// A bounded inverse is worthwhile for dense panels. Sparse gathers use
// two words per request even on a very large or unknown source axis.
inline bool direct_lookup(size_t extent, size_t count) noexcept {
    return extent <= (size_t(1)<<20) && count >= extent/4 + (extent%4 != 0);
}

} // namespace selection_detail

// The lookup borrows both the selection and its prepared storage. Each
// source entry may contribute multiple output ordinals in increasing order.
struct MinorLookup {
    Selection minor{};
    const size_t *head = nullptr, *next = nullptr;
    size_t extent = 0; // direct head extent, or zero for hashed and unprepared selectors

    // Emit all output occurrences of one source coordinate. The visitor
    // may report errors through the calling library's exception boundary.
    template<class Emit>
    void each(size_t key, Emit &&emit) const {
        if (head) {
            if (extent) {
                if (key < extent)
                    for (size_t j = head[key]; j != SIZE_MAX; j = next[j]) emit(j);
            } else {
                const size_t h = selection_detail::bucket(key,minor.count);
                for (size_t j = head[h]; j != SIZE_MAX; j = next[j])
                    if (minor.positions[j] == key) emit(j);
            }
        } else if (minor.positions) {
            for (size_t j = 0; j < minor.count; ++j)
                if (minor.positions[j] == key) emit(j);
        } else if (!minor.step) {
            if (key == minor.first)
                for (size_t j = 0; j < minor.count; ++j) emit(j);
        } else {
            if (minor.reverse ? key > minor.first : key < minor.first) return;
            const size_t d = minor.reverse ? minor.first-key : key-minor.first;
            if (!(d%minor.step) && d/minor.step < minor.count) emit(d/minor.step);
        }
    }
};

// Scratch size in size_t words, saturated on overflow. Pass SIZE_MAX for
// an unknown source extent. Affine selections require no preparation.
inline size_t lookup_words(size_t extent, Selection minor) noexcept {
    if (!minor.positions || !minor.count) return 0;
    const size_t n = selection_detail::direct_lookup(extent,minor.count) ? extent : minor.count;
    return n > SIZE_MAX-minor.count ? SIZE_MAX : n+minor.count;
}

// Prepare in disjoint caller storage. Smaller budgets fall back to a scan
// without writing work. Invalid selections leave out unchanged.
[[nodiscard]] inline bool prepare_lookup(size_t extent, Selection minor, size_t *work,
                                         size_t capacity, MinorLookup *out) noexcept {
    if (!out || !selection_fits(minor,extent)) return false;
    const size_t words = lookup_words(extent,minor), n = minor.count;
    if (!words || !work || words > capacity || words > SIZE_MAX/sizeof(size_t)) {
        *out = {minor};
        return true;
    }
    // Build backwards so a collision chain also preserves ordinal order.
    const bool direct = selection_detail::direct_lookup(extent,n);
    const size_t heads = direct ? extent : n;
    size_t *next = work+heads;
    __builtin_memset(work,0xff,heads*sizeof(size_t));
    for (size_t j = n; j;) {
        const size_t key = minor.positions[--j];
        const size_t h = direct ? key : selection_detail::bucket(key,n);
        next[j] = work[h];
        work[h] = j;
    }
    *out = {minor,work,next,direct ? extent : 0};
    return true;
}

} // namespace arrayviews
