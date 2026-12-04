If the download link is dead, find the most recent download link here: https://github.com/microsoft/USBuildingFootprints

```
wget https://usbuildingdata.blob.core.windows.net/usbuildings-v2/Utah.geojson.zip
pip install -U geopandas pyogrio
python generate_data.py
```

## Rust query cursors

Run the self-contained Criterion suite on generated R-tree and KD-tree data with

```sh
cargo bench --bench query_cursors -- --warm-up-time 1 --measurement-time 2 --sample-size 30
```

To compare eager, item, borrowed-slice, and buffered queries on a 256 × 256 grid,
including the workload of 4,096 small R-tree queries, run

```sh
cargo bench --bench query_cursors -- 'slice_queries/box_|tiny_(collect|boxes)/' --sample-size 30 --measurement-time 2 --warm-up-time 0.6 --noplot
```

The `tiny_boxes` group sums matching IDs. The `tiny_collect` group collects one
owned vector per query and includes controls that reserve output space on the
first hit. Tree construction, query generation, and scratch allocation happen
outside the timed loops.
