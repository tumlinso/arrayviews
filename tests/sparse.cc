// SPDX-License-Identifier: Apache-2.0
// Adapted from CellShard (9f0a57f) for arrayviews.
#include <arrayviews/sparse.hh>

namespace av = arrayviews;

int main() {
    int32_t i[] = {2,1,1,2};
    int64_t p[] = {0,1,1,4};
    double x[] = {2,-1,0,9};
    av::Structure<int32_t,int64_t> s{3,4,4,av::Axis::row,p,i};
    if (!av::valid(s) || av::valid(s,true)) return 1;
    const auto t = av::transpose(s);
    if (t.cols != 3 || t.rows != 4 || t.offsets != p || t.indices != i ||
        t.axis != av::Axis::column || !av::valid(t)) return 2;
    av::Compressed<double,int32_t,int64_t> a{t,x};
    av::CompressedSlice<double,int32_t,int64_t> b;
    if (!av::slice_major(a,1,2,b) || b.origin != 1 || b.offset(1) || b.offset(2) != 3 ||
        b.cols != 2 || b.rows != 4 || b.values != x+1 || b.indices != i+1 ||
        b.offsets != p+1 || b.nnz != 3 || b.values[1] != 0) return 3;
    if (av::slice_major(a,1,UINT64_MAX,b) || av::slice_major(a,4,0,b)) return 4;
    if (!av::slice_major(a,3,0,b) || b.offset(0) || b.nnz) return 5;
    i[1] = -1;
    if (av::valid(s)) return 6;
    i[1] = 0;
    if (!av::valid(s,true)) return 7;
    p[2] = -1;
    if (av::valid(s)) return 8;
    p[2] = 1;
    s.axis = av::Axis(2);
    if (av::valid(s)) return 9;
    unsigned char unaligned[sizeof(i)+1];
    __builtin_memcpy(unaligned+1,i,sizeof(i));
    using Status = av::ScanStatus;
    auto stop = [](size_t, size_t, size_t k) {
        return k == 1 ? Status{Status::Code::stopped,17} : Status{};
    };
    auto status = av::scan_compressed<uint32_t,uint64_t>(3,4,4,p,unaligned+1,true,true,true,stop);
    if (status.code != Status::Code::stopped || status.index != 17) return 10;
    av::Compressed<double,int32_t,int64_t> empty{{0,8,0,av::Axis::row,p,nullptr},nullptr};
    if (!av::valid(empty.structure) || !av::slice_major(empty,0,0,b) || b.values) return 11;
    if (!av::valid(a) || av::transpose(a).values != x) return 12;
    a.values = nullptr;
    if (av::valid(a)) return 13;
    return 0;
}
