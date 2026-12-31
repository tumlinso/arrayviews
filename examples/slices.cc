#include <arrayviews/dense.hh>
#include <arrayviews/sparse.hh>
#include <arrayviews/selection.hh>

namespace av = arrayviews;

int main() {
    // The second row is empty. The third stores an explicit zero.
    const int64_t p[]{0,1,1,3};
    const int32_t j[]{2,0,3};
    const double x[]{1,0,5};
    av::Compressed<const double,int32_t,int64_t> a{{3,4,3,av::Axis::row,p,j},x};
    if (!av::valid(a,true)) return 1;

    av::CompressedSlice<const double,int32_t,int64_t> rows;
    if (!av::slice_major(a,1,2,rows) || rows.offset(1) != 0 ||
        rows.offset(2) != 2 || rows.values != x+1) return 2;

    // Project the last row onto columns 3, 0, 3 in request order.
    const size_t columns[]{3,0,3};
    const av::Selection panel{3,0,1,false,columns};
    double out[3]{};
    const auto index = [&](size_t i) { return rows.indices[i]; };
    const auto column = [&](size_t k) { return panel.index(k); };
    const auto copy = [&](size_t k, size_t i) { out[k] = rows.values[i]; return true; };
    if (!av::project_sorted(rows.offset(1),rows.offset(2),index,panel.count,column,copy)) return 3;
    const av::Dense<double> result{out,1,3,3,1};
    return av::transpose(result).rows == 3 && out[0] == 5 && out[1] == 0 && out[2] == 5 ? 0 : 4;
}
