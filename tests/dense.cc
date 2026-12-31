// SPDX-License-Identifier: Apache-2.0
// Adapted from CellShard (9f0a57f) for arrayviews.
#include <arrayviews/dense.hh>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
using namespace arrayviews;

void require(bool ok, const char *why) {
    if (!ok) { std::fprintf(stderr, "%s\n", why); std::exit(1); }
}

void bounds() {
    float x[128]{};
    const Dense<const float> empty{nullptr, 0, UINT64_MAX, PTRDIFF_MIN, PTRDIFF_MAX};
    require(valid(empty) && !valid(Dense<int>{nullptr, 1, 1}), "empty and null");
    require(valid(Dense<float>{x, 1, 1, PTRDIFF_MIN, PTRDIFF_MAX}), "unused strides");
    require(!valid(Dense<float>{x, 2, 1, PTRDIFF_MIN, 1}) &&
            !valid(Dense<float>{x, UINT64_MAX, 2, 2, 1}), "stride and extent overflow");
    require(check_dense_bounds(x + 4, 2, 3, -16, 4, 4, x, 28) == DenseBounds::ok &&
            check_dense_bounds(x + 4, 2, 3, -16, 4, 4, x, 27) == DenseBounds::capacity &&
            check_dense_bounds(x + 4, 2, 3, -16, 4, 4, x + 1, 28) == DenseBounds::capacity,
            "exact and short reversed backing");
    require(check_dense_bounds(x, 2, 3, 10, 4, 4, x, sizeof(x)) == DenseBounds::invalid &&
            check_dense_bounds(x, 1, 1, 0, 0, 0, x, sizeof(x)) == DenseBounds::invalid &&
            check_dense_bounds(x, 1, 1, 0, 0, 4, x, SIZE_MAX) == DenseBounds::invalid,
            "unaligned, invalid width and storage overflow");
    for (ptrdiff_t r = -7; r <= 7; ++r) for (ptrdiff_t c = -7; c <= 7; ++c) {
        bool seen[128]{}, unique = true;
        for (int i = 0; i < 5; ++i) for (int j = 0; j < 4; ++j) {
            const auto k = 64 + i*r + j*c;
            if (seen[k]) unique = false;
            seen[k] = true;
        }
        Dense<float> matrix{x + 64, 5, 4, r, c};
        require(valid(matrix) == unique && valid(matrix, false), "exact signed overlap");
    }
}

template<size_t Width>
void selected() {
    unsigned char src[32*Width], dst[32*Width]{}, expected[32*Width]{};
    for (size_t i = 0; i < sizeof(src); ++i) src[i] = static_cast<unsigned char>(23*i + 5);
    const size_t p[]{2, 0, 2}, q[]{3, 1, 0, 1}, u[]{1, 0, 1}, v[]{2, 1, 2, 0};
    constexpr ptrdiff_t w = Width;
    DenseAxis axes[]{{2, 16*w, -8*w}, {3, -4*w, w, p, u}, {4, w, w, q, v}};
    for (int z = 0; z < 2; ++z) for (int i = 0; i < 3; ++i) for (int j = 0; j < 4; ++j)
        std::memcpy(expected + (8 - 8*z + u[i] + v[j])*w, src + (8 + 16*z - 4*p[i] + q[j])*w, Width);
    require(copy_dense(src + 8*w, dst + 8*w, Width, axes, 3) &&
            !std::memcmp(dst, expected, sizeof(dst)), "signed gather and ordered repeated scatter");
    for (auto d : axes) require(!d.position, "reusable axes");
}

void runs() {
    int x[36], y[36]{};
    for (int i = 0; i < 36; ++i) x[i] = i + 1;
    const size_t rows[]{2, 0, 2};
    constexpr ptrdiff_t w = sizeof(int);
    DenseAxis axes[]{{3, 12*w, 12*w, rows}, {3, 4*w, 4*w}, {4, w, w}};
    require(copy_dense(x, y, w, axes, 3), "contiguous trailing dimensions");
    for (int i = 0; i < 36; ++i) require(y[i] == x[12*rows[i/12] + i%12], "run order");
    DenseAxis broadcast[]{{3, 12*w, 0}, {12, w, w}};
    require(copy_dense(x, y, w, broadcast, 2) && !std::memcmp(x + 24, y, 12*w), "last run wins");
    require(copy_dense(x, y, w, nullptr, 0) && y[0] == 1, "scalar");
    DenseAxis empty[]{{SIZE_MAX}, {0}};
    require(copy_dense(nullptr, nullptr, w, empty, 2), "empty before overflow");
    require(!copy_dense(x, y, w, empty, 1) && !copy_dense(x, y, 0, nullptr, 0) &&
            !copy_dense(x, y, w, nullptr, 1) && y[0] == 1, "invalid before writes");
}
}

int main() {
    int data[12]{};
    Dense<int> x{data+8,3,4,-4,1}, y;
    require(slice(transpose(x),1,1,3,2,y) && y.data == data+5 && y.row_stride == 1 &&
            y.col_stride == -4, "transpose and reversed slice");
    require(!slice(x,3,0,1,2,y) && y.data == data+5, "invalid slice");
    require(slice(x,3,4,0,0,y) && y.data == x.data, "empty slice");
    bounds();
    runs();
    selected<1>(); selected<2>(); selected<4>(); selected<8>(); selected<13>();
}
