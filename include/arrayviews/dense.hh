// SPDX-License-Identifier: Apache-2.0
// Adapted from CellShard (9f0a57f) for arrayviews.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace arrayviews {

// Borrowed matrix. data is the logical origin, strides are signed element
// counts. The caller keeps all reachable elements live and orders access.
template<class T>
struct Dense {
    T *data = nullptr;
    uint64_t rows = 0, cols = 0;
    ptrdiff_t row_stride = 0, col_stride = 0;
};

// Distinguish an invalid layout or address from a short backing span.
enum class DenseBounds : uint8_t { ok, invalid, capacity };

namespace detail {

// Absolute displacement, including the magnitude of PTRDIFF_MIN.
constexpr size_t stride_magnitude(ptrdiff_t n) noexcept {
    return n < 0 ? size_t(-(n + 1)) + 1 : size_t(n);
}

// The shortest nonzero displacement mapping to the same address has
// |dr| = |cs| / gcd(rs, cs) and |dc| = |rs| / gcd(rs, cs).
inline bool dense_overlap(uint64_t rows, uint64_t cols, ptrdiff_t rs, ptrdiff_t cs) noexcept {
    if ((rows > 1 && !rs) || (cols > 1 && !cs)) return true;
    if (rows < 2 || cols < 2) return false;
    const size_t r = stride_magnitude(rs), c = stride_magnitude(cs);
    size_t a = r, b = c;
    while (b) {
        const size_t remainder = a % b;
        a = b;
        b = remainder;
    }
    return rows > c / a && cols > r / a;
}

// Bound the four corners of a nonempty matrix without forming pointers
// outside storage. The strides are whole multiples of the scalar width.
inline DenseBounds dense_range(uintptr_t first, uint64_t rows, uint64_t cols,
                               ptrdiff_t rs, ptrdiff_t cs, size_t width, size_t alignment,
                               uintptr_t base, uintptr_t end, bool require_unique) noexcept {
    ptrdiff_t r, c, low, high;
    if (!first || first % alignment || first < base || first > end ||
        __builtin_mul_overflow(rows - 1, rs, &r) || __builtin_mul_overflow(cols - 1, cs, &c) ||
        __builtin_add_overflow(r < 0 ? r : 0, c < 0 ? c : 0, &low) ||
        __builtin_add_overflow(r > 0 ? r : 0, c > 0 ? c : 0, &high) ||
        (require_unique && dense_overlap(rows, cols, rs, cs))) return DenseBounds::invalid;
    const size_t left = stride_magnitude(low), right = size_t(high);
    if (left > PTRDIFF_MAX - right || width > PTRDIFF_MAX - right - left) return DenseBounds::invalid;
    return left <= first - base && right <= end - first && width <= end - first - right ?
        DenseBounds::ok : DenseBounds::capacity;
}

} // namespace detail

// Check a typed borrow for representable addresses and element alignment.
// The caller guarantees storage coverage. Set require_unique=false for a
// broadcast source or an explicitly ordered overlapping destination.
template<class T>
inline bool valid(Dense<T> view, bool require_unique = true) noexcept {
    if (!view.rows || !view.cols) return true;
    ptrdiff_t rs, cs;
    return !__builtin_mul_overflow(view.rows > 1 ? view.row_stride : 0, sizeof(T), &rs) &&
           !__builtin_mul_overflow(view.cols > 1 ? view.col_stride : 0, sizeof(T), &cs) &&
           detail::dense_range(reinterpret_cast<uintptr_t>(view.data), view.rows, view.cols,
               rs, cs, sizeof(T), alignof(T), 0, UINTPTR_MAX, require_unique) == DenseBounds::ok;
}

// Validate scalar alignment, byte strides and the entire reachable interval
// within [storage, storage + bytes). Empty matrices need no storage.
inline DenseBounds check_dense_bounds(const void *data, uint64_t rows, uint64_t cols,
                                      ptrdiff_t row_bytes, ptrdiff_t column_bytes, size_t width,
                                      const void *storage, size_t bytes, bool require_unique = true) noexcept {
    if (!rows || !cols) return DenseBounds::ok;
    const uintptr_t base = reinterpret_cast<uintptr_t>(storage);
    uintptr_t end;
    if (!base || __builtin_add_overflow(base, bytes, &end) || !width || width > PTRDIFF_MAX ||
        row_bytes % ptrdiff_t(width) || column_bytes % ptrdiff_t(width)) return DenseBounds::invalid;
    return detail::dense_range(reinterpret_cast<uintptr_t>(data), rows, cols, row_bytes, column_bytes,
                               width, width, base, end, require_unique);
}

// Exchange axes without moving elements.
template<class T>
constexpr Dense<T> transpose(Dense<T> x) noexcept {
    return {x.data, x.cols, x.rows, x.col_stride, x.row_stride};
}

// Borrow a rectangle. Empty slices keep the original pointer. The caller
// guarantees coverage of the input. Leave out unchanged on failure.
template<class T>
[[nodiscard]] bool slice(Dense<T> x, uint64_t row, uint64_t col, uint64_t rows,
                         uint64_t cols, Dense<T> &out) noexcept {
    if (row > x.rows || col > x.cols || rows > x.rows-row || cols > x.cols-col ||
        !valid(x,false)) return false;
    if (rows && cols) {
        ptrdiff_t r, c;
        if (__builtin_mul_overflow(row,x.row_stride,&r) ||
            __builtin_mul_overflow(col,x.col_stride,&c)) return false;
        x.data += r+c;
    }
    out = {x.data, rows, cols, x.row_stride, x.col_stride};
    return true;
}

// One logical axis in outermost-to-innermost order. Null positions mean
// 0..count-1. For a slice, rebase the origin and use the signed byte step.
// position is exclusive traversal scratch. Its initial value is ignored.
struct DenseAxis {
    size_t count = 0;
    ptrdiff_t source_bytes = 0, destination_bytes = 0;
    const size_t *source_positions = nullptr;
    const size_t *destination_positions = nullptr;
    size_t position = 0;
};

namespace detail {

// Keep the point-copy width constant in the strided inner loop. Wider
// contiguous runs pass their combined byte count once per run.
template<size_t Width>
void copy_runs(const unsigned char *src, unsigned char *dst, size_t bytes,
               DenseAxis *axes, size_t rank) noexcept {
    const DenseAxis &inner = axes[rank - 1];
    const ptrdiff_t rs = inner.source_bytes, ws = inner.destination_bytes;
    const size_t *read = inner.source_positions;
    const size_t *write = inner.destination_positions;
    for (;;) {
        ptrdiff_t from = 0, to = 0;
        for (size_t a = 0; a + 1 < rank; ++a) {
            const DenseAxis &d = axes[a];
            const size_t i = d.position;
            from += ptrdiff_t(d.source_positions ? d.source_positions[i] : i)*d.source_bytes;
            to += ptrdiff_t(d.destination_positions ? d.destination_positions[i] : i)*d.destination_bytes;
        }
        const unsigned char *x = src + from;
        unsigned char *y = dst + to;
        for (size_t i = 0; i < inner.count; ++i) {
            const ptrdiff_t p = ptrdiff_t(read ? read[i] : i)*rs;
            const ptrdiff_t q = ptrdiff_t(write ? write[i] : i)*ws;
            __builtin_memcpy(y + q, x + p, Width ? Width : bytes);
        }
        size_t a = rank - 1;
        while (a && ++axes[a - 1].position == axes[a - 1].count) axes[--a].position = 0;
        if (!a) return;
    }
}

} // namespace detail

// Copy disjoint host buffers in logical C order, including repeated gathers
// and scatters (last write wins). Callers supply validated indices, accessible
// storage and byte offsets representable in ptrdiff_t. No allocation.
// Rank zero copies one scalar. Returns false for invalid arguments or size
// overflow before writing any output.
[[nodiscard]] inline bool copy_dense(const void *source, void *destination, size_t width, DenseAxis *axes, size_t rank) noexcept {
    if (!width || (rank && !axes)) return false;
    for (size_t a = 0; a < rank; ++a) if (!axes[a].count) return true;
    if (!source || !destination) return false;

    // Fold all consecutive trailing axes into a single memcpy. Singleton
    // gathers may displace the origin and must still be visited.
    size_t bytes = width, total = width, outer = rank;
    for (size_t a = rank; a; --a) {
        DenseAxis &d = axes[a - 1];
        d.position = 0;
        if (__builtin_mul_overflow(total, d.count, &total)) return false;
        if (outer == a && !d.source_positions && !d.destination_positions &&
            (d.count == 1 || (bytes <= PTRDIFF_MAX && d.source_bytes == ptrdiff_t(bytes) &&
                              d.destination_bytes == ptrdiff_t(bytes)))) {
            bytes = total;
            --outer;
        }
    }
    const auto *src = static_cast<const unsigned char *>(source);
    auto *dst = static_cast<unsigned char *>(destination);
    if (!outer) __builtin_memcpy(dst, src, bytes);
    else switch (bytes) {
    case 1: detail::copy_runs<1>(src, dst, bytes, axes, outer); break;
    case 2: detail::copy_runs<2>(src, dst, bytes, axes, outer); break;
    case 4: detail::copy_runs<4>(src, dst, bytes, axes, outer); break;
    case 8: detail::copy_runs<8>(src, dst, bytes, axes, outer); break;
    default: detail::copy_runs<0>(src, dst, bytes, axes, outer); break;
    }
    return true;
}

} // namespace arrayviews
