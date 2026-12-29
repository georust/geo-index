If the download link is dead, find the most recent download link here: https://github.com/microsoft/USBuildingFootprints

```
wget https://usbuildingdata.blob.core.windows.net/usbuildings-v2/Utah.geojson.zip
pip install -U geopandas pyogrio
python generate_data.py
```

## Batch size for incremental queries

Run `cargo bench --bench query_cursors -- --sample-size 20 --warm-up-time 0.3 --measurement-time 1 --noplot`.
The small-window workload queries 4,096 permuted locations on a grid of 65,536 boxes. It
includes 1,024 misses and 46,214 total hits. The largest window matches 36 boxes.
Collecting starts with an empty output vector for each query. For contiguous 32-bit
IDs, the hybrid cursor can return a slice directly from the tree. It combines
fragmented results in reusable cursor-owned storage and widens 16-bit IDs there.

| Workload at size 36 | Fixed batches, shared scratch | Hybrid batches, cursor-owned scratch |
|---|---:|---:|
| Sum IDs across 4,096 small windows | 1.457 ms | 1.448 ms |
| Collect one Vec per small window | 1.499 ms | 1.518 ms |
| Collect all 65,536 R-tree IDs into one Vec | 20.46 µs | 4.10 µs |
| Obtain the first whole-tree batch and drop the cursor | 41.66 ns (36 IDs) | 42.15 ns (65,536 IDs) |

These are local Criterion point estimates on a Ryzen 9 5900X with rustc 1.98.0.
The fixed-batch baseline is commit `bda04e5`. The whole-tree hybrid query serves
all IDs in one borrowed slice at minimums of 16, 36, and 64. On the small windows,
collecting took 1.631 ms at 16 and 1.505 ms at 64. Both 36 and 64 deliver every
nonempty small window in one batch on this fixture. Smaller minimums can return
control earlier when a cursor has to gather scattered hits or compute distances.

During API selection on the same upstream base, emitting individual IDs took
1.011 ms to sum the small windows and 1.417 ms to collect them. Borrowing contiguous
runs took 1.284 ms and 1.684 ms, respectively, and delivered 14,598 runs. A whole-tree
query can expose a single borrowed run, which took 4.07 µs to collect. Ranked results
also carry computed distances, so their storage cannot be borrowed from the tree.
