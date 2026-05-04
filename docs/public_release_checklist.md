# Public release checklist

Before pushing to GitHub:

- [ ] Replace local absolute paths in `configs/demo.yaml`.
- [ ] Add a small demo tile or provide an external download link.
- [ ] Confirm the license is appropriate for your dependencies.
- [ ] Do not upload private data, large city-scale imagery, or checkpoints.
- [ ] Test `run_svim.py` on a small aligned pair of `vegetation_index_tif` and `mosaic_intersection_vote.tif`.
- [ ] Test `run_full_pipeline.py` on one small city/tile.
- [ ] Add paper citation information after acceptance.
