# Installation notes

The lightweight geospatial parts of UUGSMap require `rasterio`, `geopandas`, `numpy`, `scipy`, and `scikit-learn`.

Full UGS-OVSS inference additionally requires a CUDA-enabled deep learning environment:

```bash
conda create -n uugsmap python=3.10 -y
conda activate uugsmap
# Install a PyTorch version that matches your CUDA version first.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
```

If your environment cannot install `mmsegmentation`, you can still use the non-OVSS stages:

- `fuse_ovss.py`, if you already have true/false OVSS mosaics;
- `run_svim.py`, if you already have `mosaic_intersection_vote.tif`;
- `evaluate_points.py`.

## Checkpoints

Put optional checkpoints in `checkpoints/`. This folder is ignored by git. Do not redistribute third-party weights unless the license explicitly allows it.
