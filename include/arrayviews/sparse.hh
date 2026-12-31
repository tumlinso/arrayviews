// SPDX-License-Identifier: Apache-2.0
// Adapted from CellShard (9f0a57f) for arrayviews.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace arrayviews {

// Select the axis indexed by offsets.
enum class Axis : uint8_t { row, column };

// The major array has rows + 1 entries for CSR or cols + 1 for CSC.
// The minor array and the values each have nnz entries. Arrays are contiguous.
// The caller keeps the storage live and orders any asynchronous access.
template<class Index, class Offset = Index>
struct Structure {
    uint64_t rows = 0, cols = 0, nnz = 0;
    Axis axis = Axis::row;
    const Offset *offsets = nullptr;
    const Index *indices = nullptr;
};

// Bind mutable or const payloads without changing the borrowed index arrays.
template<class Value, class Index, class Offset = Index>
struct Compressed {
    Structure<Index, Offset> structure{};
    Value *values = nullptr;
};

// View CSR(A) as CSC(A transpose), or the converse. No entry moves.
// The input must already have a valid compressed axis.
template<class Index, class Offset>
[[nodiscard]] constexpr Structure<Index,Offset> transpose(
        Structure<Index,Offset> s) noexcept {
    return {s.cols, s.rows, s.nnz, s.axis == Axis::row ?
        Axis::column : Axis::row, s.offsets, s.indices};
}

template<class T, class I, class O>
constexpr Compressed<T,I,O> transpose(Compressed<T,I,O> x) noexcept {
    return {transpose(x.structure),x.values};
}

// Three contiguous arrays of nnz stored entries in occurrence order. Coordinates
// may repeat. The caller retains the storage and orders asynchronous access.
template<class Value, class Index>
struct Coordinate {
    uint64_t rows = 0, cols = 0, nnz = 0;
    const Index *row = nullptr;
    const Index *col = nullptr;
    Value *values = nullptr;
};

// On failure index is the offending major segment or stored position.
// A visitor that stops the scan supplies its own diagnostic index.
struct ScanStatus {
    enum class Code : uint8_t { ok, invalid_axis, invalid, stopped };
    Code code = Code::ok;
    size_t index = 0;

    // Success requires exhausting the complete structure.
    explicit operator bool() const noexcept { return code == Code::ok; }
};

// Scan a borrowed byte view in storage order, with independently signed
// index and offset storage. Sources may be unaligned. The caller guarantees
// the advertised array lengths. The visitor returns ScanStatus
// for (major, minor, slot) and may stop before validating the remaining slots.
template<class I, class O, class F>
ScanStatus scan_compressed(size_t major, uint64_t minor, size_t nnz,
        const void *offsets, const void *indices, bool signed_offsets, bool signed_indices,
        bool canonical, F visit) {
    using Code = ScanStatus::Code;
    if (major >= size_t(PTRDIFF_MAX)/sizeof(O) || nnz > size_t(PTRDIFF_MAX)/sizeof(I) ||
        !offsets || (nnz && !indices)) return {Code::invalid};
    const auto *off = static_cast<const unsigned char *>(offsets);
    const auto *ix = static_cast<const unsigned char *>(indices);
    O offset;
    __builtin_memcpy(&offset, off, sizeof(O));
    if (offset) return {Code::invalid};
    constexpr uint64_t index_sign = uint64_t(1) << (8*sizeof(I)-1);
    constexpr uint64_t offset_sign = uint64_t(1) << (8*sizeof(O)-1);
    if (signed_indices && minor > index_sign) minor = index_sign;
    if (signed_offsets && nnz >= offset_sign) return {Code::invalid};
    size_t begin = 0;
    for (size_t a = 0; a < major; ++a) {
        __builtin_memcpy(&offset, off+(a+1)*sizeof(O), sizeof(O));
        const uint64_t end = uint64_t(offset);
        if (end < begin || end > nnz) return {Code::invalid,a};
        I prior = 0;
        for (size_t k = begin; k < end; ++k) {
            I b;
            __builtin_memcpy(&b, ix+k*sizeof(I), sizeof(I));
            if (uint64_t(b) >= minor || (canonical && k != begin && b <= prior))
                return {Code::invalid,k};
            prior = b;
            const auto status = visit(a,size_t(b),k);
            if (!status) return status;
        }
        begin = size_t(end);
    }
    if (begin != nnz) return {Code::invalid,major};
    return {};
}

// Raw CSR/CSC permits repeated and unordered coordinates. Canonical
// segments require strictly increasing indices. Values are never touched.
template<class I, class O>
[[nodiscard]] bool valid(Structure<I,O> s, bool canonical = false) noexcept {
    const bool row = s.axis == Axis::row;
    if (!row && s.axis != Axis::column) return false;
    const uint64_t major = row ? s.rows : s.cols;
    if (major > SIZE_MAX || s.nnz > SIZE_MAX) return false;
    return bool(scan_compressed<I,O>(size_t(major),row ? s.cols : s.rows,size_t(s.nnz),
        s.offsets,s.indices,O(-1)<O(0),I(-1)<I(0),canonical,
        [](size_t,size_t,size_t) { return ScanStatus{}; }));
}

// Require a value for every stored occurrence, including explicit zeros.
template<class T, class I, class O>
[[nodiscard]] bool valid(Compressed<T,I,O> x, bool canonical = false) noexcept {
    return (!x.structure.nnz || x.values) && valid(x.structure,canonical);
}

// A major interval uses the original (possibly nonzero) offset base, but
// exposes indices and values starting at the first stored entry of the slice.
// It cannot be passed accidentally to a zero-based compressed consumer.
template<class T, class I, class O = I>
struct CompressedSlice {
    uint64_t rows = 0, cols = 0, nnz = 0;
    Axis axis = Axis::row;
    const O *offsets = nullptr;
    const I *indices = nullptr;
    T *values = nullptr;
    uint64_t origin = 0;

    // Return the local payload position of a major boundary.
    constexpr uint64_t offset(uint64_t i) const noexcept {
        return uint64_t(offsets[i])-origin;
    }
};

// Borrow count consecutive segments from a validated structure. Only the
// two endpoint offsets are read. Keep all source arrays alive through use.
template<class T, class I, class O>
[[nodiscard]] bool slice_major(Compressed<T,I,O> input, uint64_t first, uint64_t count,
                               CompressedSlice<T,I,O> &out) noexcept {
    const auto &s = input.structure;
    const bool row = s.axis == Axis::row;
    const uint64_t n = row ? s.rows : s.cols;
    if ((!row && s.axis != Axis::column) || first > n || count > n-first ||
        !s.offsets || (s.nnz && (!s.indices || !input.values))) return false;
    const uint64_t begin = uint64_t(s.offsets[first]);
    const uint64_t end = uint64_t(s.offsets[first+count]);
    if (end < begin || end > s.nnz) return false;
    out = {row ? count : s.rows, row ? s.cols : count, end-begin, s.axis, s.offsets+first,
        begin ? s.indices+begin : s.indices, begin ? input.values+begin : input.values, begin};
    return true;
}

namespace sparse_detail {

// Native integer buffers may be unaligned and backed by a different C++
// integer type with the same representation. Do not form typed references.
template<class T>
[[nodiscard]] T load_integer(const void *src, size_t i) noexcept {
    T value;
    __builtin_memcpy(&value, static_cast<const unsigned char *>(src) + i*sizeof(T), sizeof(T));
    return value;
}

// Store one native integer into caller-owned byte storage.
template<class T>
void store_integer(void *dst, size_t i, T value) noexcept {
    __builtin_memcpy(static_cast<unsigned char *>(dst) + i*sizeof(T), &value, sizeof(T));
}

// Check one offset window and optionally translate it in the same pass.
// Endpoint checks bound every cast, including narrowing and signed output.
template<class In, class Out, bool Write>
[[nodiscard]] bool offset_window(const void *src, size_t n, uint64_t first, uint64_t end,
                                 uint64_t base, void *dst) noexcept {
    if (!src || n >= PTRDIFF_MAX/sizeof(In) || end < first) return false;
    if constexpr (Write) {
        Out last;
        if (!dst || n >= PTRDIFF_MAX/sizeof(Out) || __builtin_add_overflow(base, end-first, &last))
            return false;
    }
    uint64_t previous = first;
    for (size_t i = 0; i <= n; ++i) {
        const In value = load_integer<In>(src, i);
        const uint64_t current = uint64_t(value);
        if (value < 0 || current < previous || current > end || (!i && current != first)) return false;
        if constexpr (Write) store_integer(dst, i, Out(base + (current-first)));
        previous = current;
    }
    return previous == end;
}

} // namespace sparse_detail

// Validate major+1 native offsets from zero through nnz. Empty rows and
// columns are allowed. The byte address need not be naturally aligned.
template<class Offset>
[[nodiscard]] bool validate_offsets(const void *src, size_t major, size_t nnz) noexcept {
    return sparse_detail::offset_window<Offset, Offset, false>(src, major, 0, nnz, 0, nullptr);
}

// Check native minor ordinals in byte storage. Preserve repeated entries
// and arbitrary order. A zero-length array may be null.
template<class Index>
[[nodiscard]] bool validate_indices(const void *src, size_t count, size_t extent) noexcept {
    if ((count && !src) || count > PTRDIFF_MAX/sizeof(Index)) return false;
    for (size_t i = 0; i < count; ++i) {
        const Index value = sparse_detail::load_integer<Index>(src, i);
        if (value < 0 || uint64_t(value) >= extent) return false;
    }
    return true;
}

// Check n+1 offsets spanning [first,end] and write base + (offset-first).
// Allow identical same-type arrays or disjoint storage. Discard output on error.
template<class In, class Out>
[[nodiscard]] bool rebase_offsets(const In *src, size_t n, uint64_t first, uint64_t end,
                                  uint64_t base, Out *dst) noexcept {
    return sparse_detail::offset_window<In, Out, true>(src, n, first, end, base, dst);
}

// Rebase n+1 native offsets in place, including in unaligned byte storage.
// Discard the buffer on error.
template<class T>
[[nodiscard]] bool rebase_offsets(void *data, size_t n, uint64_t first, uint64_t end,
                                  uint64_t base = 0) noexcept {
    return sparse_detail::offset_window<T, T, true>(data, n, first, end, base, data);
}

// Translate count validated offsets from origin first to base, including
// the initial offset when requested. Supply identical or disjoint arrays.
// Every output must fit Out.
template<class In, class Out>
void rebase_validated(const In *src, size_t count, uint64_t first, uint64_t base, Out *dst) noexcept {
    for (size_t i = 0; i < count; ++i) dst[i] = Out(base + (uint64_t(src[i])-first));
}

// Translate a validated slice into a preflighted output. The preceding run
// owns dst[0]. Write dst[1..count] only. Identical arrays are allowed.
template<class In, class Out>
void rebase_tail(const In *src, size_t count, uint64_t base, Out *dst) noexcept {
    if (count) rebase_validated(src+1, count, uint64_t(src[0]), base, dst+1);
}

// Add a validated displacement to count native integers in byte storage.
// The caller has established that all results fit T.
template<class T>
void shift_validated(void *data, size_t count, uint64_t amount) noexcept {
    if (!amount) return;
    for (size_t i = 0; i < count; ++i) {
        const auto value = sparse_detail::load_integer<T>(data, i);
        sparse_detail::store_integer(data, i, T(uint64_t(value) + amount));
    }
}

// Add a displacement to nonnegative indices, rejecting narrowing overflow.
// Discard the output on error.
template<class T>
[[nodiscard]] bool shift_indices(T *data, size_t count, uint64_t amount) noexcept {
    if ((count && !data) || count > PTRDIFF_MAX/sizeof(T)) return false;
    for (size_t i = 0; i < count; ++i)
        if (data[i] < 0 || __builtin_add_overflow(data[i], amount, data+i)) return false;
    return true;
}

} // namespace arrayviews
