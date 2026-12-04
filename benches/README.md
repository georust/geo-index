If the download link is dead, find the most recent download link here: https://github.com/microsoft/USBuildingFootprints

```
wget https://usbuildingdata.blob.core.windows.net/usbuildings-v2/Utah.geojson.zip
pip install -U geopandas pyogrio
python generate_data.py
```

## Rust query cursors

Run the self-contained Criterion benchmark with

```sh
cargo bench --bench query_cursors -- --warm-up-time 1 --measurement-time 2 --sample-size 30
```

Each tree contains the same 256 × 256 grid of points with default node sizes.
Construction happens outside the timed loop. The selective box matches 16 points.
All other queries match 65,536. The first-hit measurement includes constructing
the cursor, calling `next()` once, and dropping it.

Criterion time estimates on an Apple M4 Pro with rustc 1.98.1, release profile.
The baseline ran the same eager workloads at `e6efbb0`. The item cursor results below are from `e0d140f`.

| Query | Baseline Vec | Branch Vec | Cursor collected | First hit and drop |
| --- | ---: | ---: | ---: | ---: |
| R-tree box, whole tree | 73.1 µs | 70.9 µs | 184 µs | 37.5 ns |
| R-tree box, selective | 163 ns | 181 ns | 221 ns | 58.7 ns |
| KD-tree range | 82.4 µs | 87.2 µs | 183 µs | 9.86 ns |
| KD-tree radius | 93.8 µs | 99.1 µs | 178 µs | 9.43 ns |
| R-tree neighbors, unbounded | 2.08 ms | 2.21 ms | 2.23 ms | 513 ns |

At `e0d140f`, collecting a whole-tree box, range, or radius cursor took
1.8–2.6× the corresponding bulk query on this grid.
Neighbor searches share the cursor's priority queue traversal. Both full-result
neighbor paths measured about 6–7% slower than the baseline.

## Borrowed slice queries

The following measurements use the same grid and machine. Each of the first
four timings produces an owned `Vec<u32>`. The slice cursor appends each batch
with `Indices::extend_vec`. The buffered cursor fills a reusable 64-ID buffer
and appends each batch to the vector. The last column measures obtaining the first borrowed
slice and dropping the cursor, including setup.

```sh
cargo bench --bench query_cursors -- slice_queries --warm-up-time 0.5 --measurement-time 1 --sample-size 20 --noplot
```

| Query | Hits | Bulk Vec | Item cursor to Vec | Slice cursor to Vec | 64-ID buffer to Vec | First slice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-tree box | 65,536 | 3.02 µs | 128 µs | 3.03 µs | 18.6 µs | 18.3 ns |
| R-tree box | 16,384 | 10.8 µs | 34.8 µs | 13.4 µs | 9.76 µs | 29.6 ns |
| R-tree box | 16 | 52 ns | 179 ns | 56.2 ns | 70.5 ns | 26.3 ns |
| KD-tree range | 65,536 | 84.2 µs | 175 µs | 63.7 µs | 64 µs | 10.2 ns |
| KD-tree range | 16,384 | 22.1 µs | 45.9 µs | 20.9 µs | 21.2 µs | 25.7 ns |
| KD-tree range | 16 | 326 ns | 472 ns | 484 ns | 380 ns | 38.2 ns |
| KD-tree radius | 65,536 | 95.1 µs | 180 µs | 66.6 µs | 63.8 µs | 10.7 ns |
| KD-tree radius | 12,853 | 22.1 µs | 43.8 µs | 22.7 µs | 22.6 µs | 18.9 ns |
| R-tree, 4,096 tiny boxes | 46,214 total | 1.002 ms | 1.195 ms | 1.199 ms | 0.912 ms | — |

KD-tree rows retain their earlier measurements. The many-tiny-boxes row times the full set of queries described below, producing
one vector per query.

A box containing the R-tree root returns one borrowed slice. In that case,
materializing the vector costs one allocation and a copy of the packed IDs.
The quarter-grid box exercises both contained subtrees and partially covered
leaves. KD-tree range and radius queries check leaf coordinates before yielding
a run. Internal pivots can yield singleton batches. Nearest-neighbor queries
yield IDs in distance order, which can interleave leaves.

## Many tiny R-tree queries

This workload indexes 65,536 boxes of size 0.25 × 0.25 on the 256 × 256 grid.
Each iteration searches 4,096 distinct locations in a deterministic permuted
order. Equal numbers of query windows have side lengths 0.25 (in a gap), 0.125,
2, and 5. There are 1,024 misses and 46,214 hits. Each timed iteration sums the IDs
or produces one owned vector per query. Tree construction, query generation,
and scratch allocation happen outside the timed loops. Before timing, every
buffer size and the item cursor are checked against the eager query for all
4,096 windows.

```sh
cargo bench --bench query_cursors -- 'slice_queries/box_|tiny_(collect|boxes)/' --sample-size 30 --measurement-time 2 --warm-up-time 0.6 --noplot
```

| Consumer | Nonempty deliveries | Sum IDs | Collect a Vec per query | Previous Vec time at `4a90c4e` |
| --- | ---: | ---: | ---: | ---: |
| Bulk Vec | 3,072 | 1.062 ms | 1.002 ms | 1.121 ms |
| Item cursor | 46,214 | 0.647 ms | 1.195 ms | 1.700 ms |
| Borrowed slices | 14,598 | 0.615 ms | 1.199 ms | 1.097 ms |
| 1-ID buffer | 46,214 | 0.990 ms | 1.513 ms | 1.462 ms |
| 4-ID buffer | 13,085 | 0.780 ms | 1.357 ms | 1.281 ms |
| 8-ID buffer | 8,071 | 0.732 ms | 1.179 ms | 1.154 ms |
| 12-ID buffer | 5,063 | 0.712 ms | 1.087 ms | 1.021 ms |
| 16-ID buffer | 5,060 | 0.746 ms | 1.128 ms | 0.990 ms |
| 24-ID buffer | 4,063 | 0.719 ms | 0.976 ms | 0.931 ms |
| 32-ID buffer | 4,060 | 0.707 ms | 0.988 ms | 0.934 ms |
| 36-ID buffer | 3,072 | 0.708 ms | 0.958 ms | 0.908 ms |
| 64-ID buffer | 3,072 | 0.796 ms | 0.912 ms | 0.922 ms |

The eager, item, borrowed-slice and buffered paths use the same packed sibling
scan, level boundaries, and contained-subtree shortcut. Each partial leaf is
consumed in packed order. The eager query pushes matching IDs straight into
its result vector. The item cursor can stop after each hit.

### Buffering cost

The buffered cursor wraps the borrowed-slice cursor. The following measurements
compare these two paths with identical downstream work. The reserved-vector
control gives both paths capacity for 36 IDs on the first hit, enough for every
window in this fixture. Misses allocate nothing in either path.

| Consumer work, 4,096 queries | Borrowed slices | 64-ID buffer | Buffered time change |
| --- | ---: | ---: | ---: |
| Sum IDs | 0.615 ms | 0.796 ms | +29.4% |
| Collect, grow vector on demand | 1.199 ms | 0.912 ms | -24.0% |
| Collect, reserve 36 IDs on first hit | 0.833 ms | 0.831 ms | -0.2% |

Buffering reduces 14,598 borrowed runs to 3,072 deliveries. Summing IDs costs
an extra 44 ns per query with the 64-ID buffer. With output allocation held
constant, the 95% timing intervals overlap (0.820–0.846 ms for slices and
0.822–0.841 ms for the buffer). That comparison measures the net effect of
the scratch copy and fewer deliveries.
