# arrayviews

Borrow dense, CSR, CSC and COO matrices in C++20. Slice and transpose them
without copying the data. The four headers have no library dependencies.
You supply the storage, including any scratch space.

```cpp
#include <arrayviews/sparse.hh>

int main() {
    namespace av = arrayviews;
    const int64_t p[]{0,1,1,3};
    const int32_t j[]{2,0,3};
    const double x[]{1,0,5};
    av::Compressed<const double,int32_t,int64_t> a{{3,4,3,av::Axis::row,p,j},x};
    if (!av::valid(a,true)) return 1;

    // CSR of a becomes CSC of its transpose. All three arrays stay put.
    auto b = av::transpose(a);
    av::CompressedSlice<const double,int32_t,int64_t> columns;
    if (!av::slice_major(b,1,2,columns)) return 2;
    return columns.offset(1) == 0 && columns.values == x+1 ? 0 : 3;
}
```

The first selected column is empty. The next contains a stored zero and a
five. The slice borrows the original offsets, so use `offset(i)` for a local
position or `rebase_offsets` to write a zero-based array.

## Which header?

* [dense.hh](include/arrayviews/dense.hh) provides `Dense<T>`, `valid`,
  `transpose` and `slice`. Strides count **elements** and may be negative.
  Point `data` at the logical origin. `valid(x,false)` permits broadcasts.
  `check_dense_bounds` and the multidimensional `copy_dense` take **byte**
  strides. Copies require disjoint buffers and one scratch axis per dimension.
* [sparse.hh](include/arrayviews/sparse.hh) separates `Structure<I,O>` from
  values in `Compressed<T,I,O>`. Offsets default to the index type.
  `Axis::row` selects CSR and `Axis::column` selects CSC. `valid(a)` permits
  repeated and unordered coordinates. Pass `true` for strictly increasing
  indices within each segment. `Coordinate<T,I>` describes three COO arrays.
* [selection.hh](include/arrayviews/selection.hh) describes affine, reversed,
  broadcast and repeated selections. Compose them with `compose_selection`.
  `prepare_lookup` uses caller scratch or falls back to a scan. The
  [example](examples/slices.cc) projects a sparse row onto columns 3, 0, 3.
* [ranges.hh](include/arrayviews/ranges.hh) locates uneven partitions and
  orders requests for compressed rows or columns. Each `Range{start,count}`
  uses zero-based 64-bit coordinates. `order_runs` takes one `ReadRun`
  scratch slot per input range. `read_ordered` calls your reader in source
  order, reuses overlapping data and restores request order. See the
  [callback example](tests/ranges.cc).

Keep borrowed arrays and position maps alive through the last consumer.
All indices are zero-based. Validate input sizes before forming a view.
A pointer alone cannot establish the size of its allocation.

## Use

Add `include/` to your compiler search path. The headers use GCC or Clang
builtins for checked arithmetic.

```sh
c++ -std=c++20 -Iinclude examples/slices.cc -o slices
./slices
```

For CMake 3.21 or newer, use `add_subdirectory(arrayviews)` or install
the headers and use `find_package(arrayviews CONFIG REQUIRED)`. Link the
interface target `arrayviews::arrayviews`.

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/build/site"
```

Adapted from CellShard revision `9f0a57f`. [Apache License 2.0](LICENSE).
