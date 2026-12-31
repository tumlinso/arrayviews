// SPDX-License-Identifier: Apache-2.0
// Adapted from CellShard (9f0a57f) for arrayviews.
#include <arrayviews/ranges.hh>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
using namespace arrayviews;

void require(bool ok, const char *why) {
    if (!ok) { std::fprintf(stderr, "%s\n", why); std::exit(1); }
}

void partitions() {
    constexpr uint64_t offsets[]{3,3,7,7,9,13,13};
    for (size_t row = 0; row <= 13; ++row) {
        size_t expected = 6;
        for (size_t j = 0; j < 6; ++j)
            if (offsets[j] <= row && row < offsets[j+1]) expected = j;
        require(find_partition(offsets,6,row) == expected, "empty and uneven parts");
    }
    const size_t gather[]{7,8,7,10,7};
    auto index = [&](size_t i) { return gather[i]; };
    require(find_partition<uint64_t>(nullptr,0,0) == 0 &&
            partition_run<uint64_t>(nullptr,0,0,index) == 0 &&
            partition_run<uint64_t>(nullptr,0,0,1,false,0) == 0 &&
            partition_run(offsets,3,5,index) == 3 && partition_run(offsets,3,2,index) == 2 &&
            partition_run(offsets,1,6,2,true,8) == 2 && partition_run(offsets,1,3,2,false,8) == 2 &&
            partition_run(offsets,1,3,0,false,8) == 8, "forward, reverse, repeated and gathered runs");
}

template<class T>
void unaligned() {
    const T input[]{35,35,38,40};
    unsigned char bytes[sizeof(input)+1];
    auto *data = bytes+1;
    std::memcpy(data,input,sizeof(input));
    require(rebase_offsets<T>(data,3,35,40) && validate_offsets<T>(data,3,5) &&
            validate_indices<T>(data,4,6) && !validate_indices<T>(data,4,5), "unaligned bounds");
    shift_validated<T>(data,4,35);
    require(!std::memcmp(data,input,sizeof(input)), "restore original unaligned offsets");
}

void rebasing() {
    unaligned<int8_t>(); unaligned<uint8_t>();
    unaligned<int16_t>(); unaligned<uint16_t>();
    unaligned<int32_t>(); unaligned<uint32_t>();
    unaligned<int64_t>(); unaligned<uint64_t>();
    const uint64_t source[]{UINT64_MAX-10,UINT64_MAX-8,UINT64_MAX};
    int8_t output[3]{};
    require(rebase_offsets(source,2,source[0],source[2],117,output) &&
            output[0] == 117 && output[1] == 119 && output[2] == 127 &&
            !rebase_offsets(source,2,source[0],source[2],118,output) &&
            !rebase_offsets(source,2,source[0],source[2],UINT64_MAX,output), "checked narrowing");
    int offsets[]{5,5,7,9};
    require(rebase_offsets(offsets,3,5,9,10,offsets) && offsets[1] == 10 && offsets[3] == 14,
            "typed in-place rebase");
    rebase_tail(offsets,3,0,offsets);
    require(offsets[0] == 10 && offsets[1] == 0 && offsets[2] == 2 && offsets[3] == 4,
            "preserve preceding offset");
    const int bad[]{0,3,2,4}, negative[]{-1}, zero[]{0};
    require(!validate_offsets<int>(bad,3,4) && !validate_offsets<int>(bad,0,1) &&
            !validate_offsets<int>(negative,0,UINT64_MAX) && !validate_indices<int>(negative,1,SIZE_MAX) &&
            !validate_offsets<int>(nullptr,0,0) && !validate_offsets<int>(zero,PTRDIFF_MAX/sizeof(int),0) &&
            !validate_indices<int>(zero,PTRDIFF_MAX/sizeof(int)+1,1) && validate_offsets<int>(zero,0,0) &&
            validate_indices<int>(nullptr,0,0), "invalid and empty sparse structures");
    uint8_t idx[]{8,9};
    require(shift_indices(idx,2,246) && idx[0] == 254 && idx[1] == 255 && !shift_indices(idx,2,1),
            "index overflow");
    const size_t positions[]{6,7,8,8,9};
    require(consecutive_run(6,5,[&](size_t i) { return positions[i]; }) == 3, "duplicate ends a run");
}

// Compare source ordering and overlap elimination with direct logical copies.
template<class Offset>
void ordered(Offset offset, const int32_t *p) {
    uint32_t state = 517;
    auto random = [&] { return state = 1664525u*state + 1013904223u; };
    for (int trial = 0; trial < 500; ++trial) {
        Range requested[12];
        int32_t offsets[97]{}, indices[120]{};
        double values[120]{};
        bool covered[8]{};
        ReadRun runs[12];
        for (auto &item : requested) {
            item.start = random()%9;
            item.count = random()%(9-item.start);
        }
        const size_t n = order_runs(requested,12,offset,runs);
        uint32_t cursor = 0;
        auto read = [&](Range range, size_t entry, double *x, int32_t *id, int32_t *out) {
            require(range.start >= cursor && range.count, "read only new data in ascending source order");
            cursor = range.start+range.count;
            for (size_t i = range.start; i < cursor; ++i) {
                covered[i] = true;
                for (int k = p[i]; k < p[i+1]; ++k, ++entry) {
                    x[entry] = k + 0.25;
                    id[entry] = 100-k;
                }
                out[i-range.start+1] = int32_t(entry);
            }
            return 0;
        };
        require(!read_ordered(runs,n,offset,values,indices,offsets,0,read), "ordered execution");
        int entry = 0, col = 0;
        for (auto range : requested) {
            for (size_t i = range.start; i < range.start+range.count; ++i) {
                require(covered[i] && offsets[col++] == entry, "column order including empty columns");
                for (int k = p[i]; k < p[i+1]; ++k, ++entry)
                    require(values[entry] == k+0.25 && indices[entry] == 100-k, "overlap values and indices");
            }
        }
        require(offsets[col] == entry, "terminal offset");
        if (n) {
            int calls = 0;
            auto fail = [&](Range, size_t, double *, int32_t *, int32_t *) { ++calls; return 5; };
            require(read_ordered(runs,n,offset,values,indices,offsets,0,fail) == 5 && calls == 1,
                    "stop at first backend error");
        }
    }
}
} // namespace

int main() {
    partitions();
    rebasing();
    constexpr int32_t p[]{0,1,1,4,5,5,9,9,10};
    struct Group { uint64_t bytes, entries; };
    Group groups[9];
    for (size_t i = 0; i < 9; ++i) groups[i] = {23*i, UINT64_MAX-10+uint64_t(p[i])};
    ordered(p,p);
    ordered([&](size_t i) { return groups[i].entries; },p);
}
