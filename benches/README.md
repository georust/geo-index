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

On this grid, collecting a whole-tree box, range, or radius cursor costs
1.8–2.6× the branch's bulk query. Those three eager APIs retain their bulk loops.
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
| R-tree box | 65,536 | 73.8 µs | 177 µs | 3.11 µs | 12.8 µs | 11 ns |
| R-tree box | 16,384 | 20.1 µs | 46.7 µs | 15.1 µs | 9.91 µs | 70.8 ns |
| R-tree box | 16 | 177 ns | 233 ns | 127 ns | 122 ns | 45.9 ns |
| KD-tree range | 65,536 | 84.2 µs | 175 µs | 63.7 µs | 64 µs | 10.2 ns |
| KD-tree range | 16,384 | 22.1 µs | 45.9 µs | 20.9 µs | 21.2 µs | 25.7 ns |
| KD-tree range | 16 | 326 ns | 472 ns | 484 ns | 380 ns | 38.2 ns |
| KD-tree radius | 65,536 | 95.1 µs | 180 µs | 66.6 µs | 63.8 µs | 10.7 ns |
| KD-tree radius | 12,853 | 22.1 µs | 43.8 µs | 22.7 µs | 22.6 µs | 18.9 ns |
| R-tree, 4,096 tiny boxes | 46,214 total | 1.06 ms | 1.61 ms | 1.84 ms | 1.74 ms | — |

The many-tiny-boxes row times the full set of queries described below, producing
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
2, and 5. There are 1,024 misses and 46,214 hits. The two timing columns measure summing all IDs and collecting each query into an owned vector, respectively. Index construction, query generation, and scratch allocation
are outside the timed loops. The benchmark also checks buffered results against
the eager query for every window and counts nonempty deliveries outside timing.

```sh
cargo bench --bench query_cursors -- tiny_boxes --sample-size 30 --measurement-time 2 --warm-up-time 1 --noplot
cargo bench --bench query_cursors -- tiny_collect --sample-size 20 --measurement-time 1 --warm-up-time 0.5 --noplot
```

| Consumer | Nonempty deliveries | Sum IDs, 4,096 queries | Collect a Vec per query |
| --- | ---: | ---: | ---: |
| Bulk Vec | 3,072 | 0.979 ms | 1.06 ms |
| Item cursor | 46,214 | 1.218 ms | 1.61 ms |
| Borrowed slices | 14,598 | 1.363 ms | 1.84 ms |
| 4-ID buffer | 13,085 | 1.480 ms | 1.89 ms |
| 16-ID buffer | 5,060 | 1.406 ms | 1.69 ms |
| 64-ID buffer | 3,072 | 1.387 ms | 1.74 ms |

On the same Apple M4 Pro, a 64-ID buffer cut consumer deliveries by 79%
relative to borrowed slices. For this simple Rust sum the two timings were
close (Criterion intervals of 1.364–1.412 ms buffered and 1.337–1.393 ms
borrowed). The buffer coalesces results within each query. Its capacity also
determines how many hits can accumulate before control returns to the caller.
