// SPDX-License-Identifier: Apache-2.0
// Adapted from CellShard (9f0a57f) for arrayviews.
#pragma once

#include <arrayviews/sparse.hh>
#include <stddef.h>
#include <stdint.h>

namespace arrayviews {

// Find the first part ending after row or return parts. The exclusive ends
// must be nondecreasing. For a table with holes, also check the part's start.
template<class End>
[[nodiscard]] size_t partition_at(size_t parts, uint64_t row, End end) noexcept {
    size_t first = 0;
    while (first < parts) {
        const size_t middle = first + (parts-first)/2;
        if (row >= end(middle)) first = middle+1;
        else parts = middle;
    }
    return first;
}

// Locate row in a validated, nondecreasing prefix array of parts+1 offsets.
// Empty parts own no rows. Return parts outside the covered interval.
template<class Offset>
[[nodiscard]] size_t find_partition(const Offset *boundaries, size_t parts, uint64_t row) noexcept {
    if (!parts || row < uint64_t(boundaries[0])) return parts;
    return partition_at(parts, row, [boundaries](size_t i) { return uint64_t(boundaries[i+1]); });
}

// Count affine positions in the current part. The first position is in
// this part. A zero step repeats it. Reverse walks also use a step magnitude.
template<class Offset>
[[nodiscard]] uint64_t partition_run(const Offset *boundaries, size_t part, uint64_t first,
                                     uint64_t step, bool reverse, uint64_t remaining) noexcept {
    if (!remaining || !step) return remaining;
    const uint64_t distance = reverse ? first-uint64_t(boundaries[part])
                                      : uint64_t(boundaries[part+1])-1-first;
    const uint64_t count = 1 + distance/step;
    return count < remaining ? count : remaining;
}

// Count gathered positions until the first change of part. index(i) uses
// relative positions. Position zero has already been resolved to part.
template<class Offset, class Index>
[[nodiscard]] size_t partition_run(const Offset *boundaries, size_t part, size_t remaining, Index index) {
    if (!remaining) return 0;
    const uint64_t first = boundaries[part], end = boundaries[part+1];
    size_t count = 1;
    while (count < remaining) {
        const uint64_t row = index(count);
        if (row < first || row >= end) break;
        ++count;
    }
    return count;
}

// Count consecutive positions starting at first. index(i) reads the ith
// position relative to first. The caller has already resolved position zero.
template<class Index>
[[nodiscard]] size_t consecutive_run(size_t first, size_t remaining, Index index) {
    size_t count = remaining != 0;
    while (count < remaining && count <= SIZE_MAX-first && index(count) == first+count) ++count;
    return count;
}

// Order caller-owned read descriptors or indices in place. The comparison
// includes logical position whenever equal keys must retain occurrence order.
template<class T, class Before>
void sort_source_order(T *runs, size_t count, Before before) noexcept {
    const auto sift = [runs, before](size_t root, size_t n) noexcept {
        const auto run = runs[root];
        while (root < n/2) {
            size_t child = 2*root+1;
            if (child+1 < n && before(runs[child], runs[child+1])) ++child;
            if (!before(run, runs[child])) break;
            runs[root] = runs[child];
            root = child;
        }
        runs[root] = run;
    };
    for (size_t root = count/2; root;) sift(--root, count);
    for (size_t end = count; end > 1;) {
        const auto last = runs[--end];
        runs[end] = runs[0];
        runs[0] = last;
        sift(0, end);
    }
}

// A zero-based interval of major vectors and its destination in request order.
struct Range { uint64_t start = 0, count = 0; };
// Source interval and the first output column and entry in request order.
struct ReadRun { Range source; size_t output_column, output_entry; };

namespace range_detail {
template<class Offset>
concept OffsetReader = requires(Offset offset, size_t i) { offset(i); };
} // namespace range_detail

// Merge adjacent Range{start,count} requests then sort by source start,
// retaining disjoint logical output positions in each ReadRun{source,output_column,
// output_entry}. Supply count slots and validated ranges, offsets and cumulative
// sizes. offset(i) reads the cumulative entry count at boundary i, including
// the terminal boundary. Keep its source stable and disjoint from runs through
// execution. Return the number of slots used.
template<range_detail::OffsetReader Offset>
[[nodiscard]] size_t order_runs(const Range *ranges, size_t count, Offset offset, ReadRun *runs) noexcept {
    size_t columns = 0, entries = 0, used = 0;
    bool sorted = true;
    const auto before = [](const ReadRun &a, const ReadRun &b) { return a.source.start < b.source.start; };
    for (size_t i = 0; i < count; ++i) {
        const auto range = ranges[i];
        if (!range.count) continue;
        if (used && runs[used-1].source.start + runs[used-1].source.count == range.start) {
            runs[used-1].source.count += range.count;
        } else {
            runs[used] = {range, columns, entries};
            if (used && sorted) sorted = !before(runs[used], runs[used-1]);
            ++used;
        }
        columns += range.count;
        entries += size_t(offset(range.start+range.count) - offset(range.start));
    }
    if (!sorted) sort_source_order(runs, used, before);
    return used;
}

// Plan the same runs from a contiguous array of cumulative entry counts.
template<class Offset>
[[nodiscard]] size_t order_runs(const Range *ranges, size_t count, const Offset *p, ReadRun *runs) noexcept {
    return order_runs(ranges, count, [p](size_t i) { return p[i]; }, runs);
}

namespace range_detail {

// Visit unread source intervals, copying shared prefixes from earlier output.
// Keep the contiguous rebase_tail specialization for array inputs.
template<class Source, class Value, class Index, class Out, class Status, class Read>
[[nodiscard]] Status read_runs(const ReadRun *runs, size_t count, Source &p, Value *values,
                               Index *indices, Out *offsets, Status success, Read &read) noexcept {
    const auto offset = [&](size_t i) {
        if constexpr (OffsetReader<Source>) return p(i);
        else return p[i];
    };
    static_assert(__is_trivially_copyable(Value) && __is_trivially_copyable(Index));
    decltype(runs->source.start) covered = 0;
    ReadRun anchor{};
    for (size_t r = 0; r < count; ++r) {
        const auto &run = runs[r];
        auto range = run.source;
        const auto end = range.start + range.count;
        size_t column = run.output_column, entry = run.output_entry;
        // The run reaching farthest right contains the entire shared prefix.
        // Its logical output is disjoint from this run's destination.
        if (range.start < covered) {
            const auto shared_end = end < covered ? end : covered;
            const auto shared = shared_end - range.start;
            const size_t entries = size_t(offset(shared_end) - offset(range.start));
            if (entries) {
                const size_t from = anchor.output_entry + size_t(offset(range.start) - offset(anchor.source.start));
                __builtin_memcpy(values + entry, values + from, entries*sizeof(*values));
                __builtin_memcpy(indices + entry, indices + from, entries*sizeof(*indices));
            }
            if constexpr (OffsetReader<Source>) {
                const uint64_t first = p(range.start);
                for (size_t i = 0; i < shared; ++i)
                    offsets[column+i+1] = Out(entry + (p(range.start+i+1)-first));
            } else rebase_tail(p + range.start, shared, entry, offsets + column);
            column += shared;
            entry += entries;
            range.start = shared_end;
            range.count = end - shared_end;
        }
        if (!range.count) continue;
        const auto status = read(range, entry, values, indices, offsets + column);
        if (status != success) return status;
        anchor = run;
        covered = end;
    }
    return success;
}

} // namespace range_detail

// Execute order_runs in source order. The callback receives only unread
// intervals, an absolute output entry offset, both full payload arrays and
// the offset tail to fill. Initialize offsets[0] before calling. On error
// discard output. Values and indices must be trivially copyable. Supply the
// same source offsets as order_runs and disjoint, fully sized output arrays.
template<range_detail::OffsetReader Offset, class Value, class Index, class Out, class Status, class Read>
[[nodiscard]] Status read_ordered(const ReadRun *runs, size_t count, Offset offset, Value *values,
                                  Index *indices, Out *offsets, Status success, Read &&read) noexcept {
    return range_detail::read_runs(runs, count, offset, values, indices, offsets, success, read);
}

// Execute the same plan from a contiguous array of cumulative entry counts.
template<class Offset, class Value, class Index, class Out, class Status, class Read>
[[nodiscard]] Status read_ordered(const ReadRun *runs, size_t count, const Offset *p, Value *values,
                                  Index *indices, Out *offsets, Status success, Read &&read) noexcept {
    return range_detail::read_runs(runs, count, p, values, indices, offsets, success, read);
}

} // namespace arrayviews
