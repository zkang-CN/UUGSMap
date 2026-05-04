# UUGSMap

**UUGSMap** is an unsupervised framework for large-scale urban green space mapping from multispectral remote sensing imagery. It combines open-vocabulary semantic segmentation and semantic-guided vegetation index mapping to generate pixel-level urban green space maps without manual training labels.

The framework contains two main modules:

1. **UGS-OVSS**: Open-vocabulary semantic segmentation for initial urban green space extraction.
2. **SVIM**: Semantic-guided Vegetation Index Mapping for city-adaptive green space refinement.

<p align="center">
  <img src="docs/framework.png" width="850">
</p>

---

## Highlights

- Training-free urban green space mapping
- Open-vocabulary semantic segmentation for urban green space extraction
- True-color and false-color dual-branch semantic inference
- Spatial intersection fusion for reducing false positives
- Semantic-guided vegetation index thresholding
- City-adaptive threshold estimation using Gaussian Intersection
- GeoTIFF output for GIS-based analysis
- Optional point-based accuracy assessment

---

## Installation

We recommend using a Conda environment.

```bash
conda create -n uugsmap python=3.10 -y
conda activate uugsmap

pip install -r requirements.txt
pip install -e .
```

For GPU-based UGS-OVSS inference, please make sure that PyTorch, CUDA, and related segmentation dependencies are correctly installed.

---

## Data Preparation

UUGSMap requires a georeferenced multispectral image and optional validation points.

### 1. Multispectral image

Please prepare a cloud-free multispectral GeoTIFF. Sentinel-2 Level-2A surface reflectance imagery is recommended.

The image should contain at least four bands:

| Band | Usage |
|---|---|
| Blue | true-color rendering and EVI calculation |
| Green | true/false-color rendering |
| Red | true-color rendering and vegetation index calculation |
| NIR | false-color rendering and vegetation index calculation |

The recommended band order is:

```text
Band 1: Blue
Band 2: Green
Band 3: Red
Band 4: NIR
```

If your band order is different, please modify it in `configs/demo.yaml`.

```yaml
bands:
  blue: 1
  green: 2
  red: 3
  nir: 4
```

### 2. Validation points, optional

Validation points are only required for accuracy assessment.

The point file can be a Shapefile, GeoPackage, or GeoJSON. It should contain a binary label field:

| Value | Meaning |
|---|---|
| 1 | urban green space |
| 0 | non-green background |

Example:

```yaml
evaluation:
  validation_points: ./examples/shenzhen/validation_points.shp
  label_field: classvalue
  green_value: 1
```

### 3. Minimal inputs

| Task | Required input |
|---|---|
| Full pipeline | multispectral GeoTIFF |
| SVIM only | vegetation index GeoTIFF + fused OVSS GeoTIFF |
| Evaluation only | green mask GeoTIFF + validation points |

---

## Quick Start

Edit the configuration file:

```bash
configs/demo.yaml
```

Then run the full pipeline:

```bash
python scripts/run_full_pipeline.py --config configs/demo.yaml
```

The final urban green space map will be saved as:

```text
outputs/city_name/svim/green_mask_gaussian_intersection.tif
```

Accuracy metrics, if validation points are provided, will be saved as:

```text
outputs/city_name/evaluation/metrics.csv
```

---

## Step-by-step Usage

### 1. Crop large GeoTIFF into tiles

```bash
python scripts/crop_tiles.py --config configs/demo.yaml
```

### 2. Render true-color and false-color images

```bash
python scripts/render_true_false.py --config configs/demo.yaml
```

### 3. Run UGS-OVSS inference

```bash
python scripts/run_ovss.py --config configs/demo.yaml
```

### 4. Fuse true-color and false-color OVSS results

```bash
python scripts/fuse_ovss.py --config configs/demo.yaml
```

### 5. Run SVIM

```bash
python scripts/run_svim.py --config configs/demo.yaml
```

### 6. Evaluate with validation points

```bash
python scripts/evaluate_points.py --config configs/demo.yaml
```

---

## Configuration Example

A minimal configuration file is shown below.

```yaml
city_name: shenzhen

input:
  multispectral_tif: ./examples/shenzhen/S2_multispectral.tif
  validation_points: ./examples/shenzhen/validation_points.shp

output:
  work_dir: ./outputs/shenzhen

bands:
  blue: 1
  green: 2
  red: 3
  nir: 4

tiling:
  tile_size: 512
  stride: 512

ovss:
  rgb_prompt_file: ./prompts/cls_UG_RGB_MultiKeys.txt
  false_color_prompt_file: ./prompts/cls_UG_NIRGB_MultiKeys.txt
  device: cuda

fusion:
  method: intersection

svim:
  vegetation_index: EVI
  threshold_method: gaussian_intersection

evaluation:
  label_field: classvalue
  green_value: 1
```

---

## Output Structure

After running UUGSMap, the outputs are organized as follows:

```text
outputs/
└── city_name/
    ├── tiles/
    ├── rendered/
    │   ├── true_color/
    │   └── false_color/
    ├── ovss/
    │   ├── true_color/
    │   └── false_color/
    ├── mosaic/
    │   ├── ovss_true_color.tif
    │   ├── ovss_false_color.tif
    │   └── mosaic_intersection_vote.tif
    ├── svim/
    │   ├── vegetation_index.tif
    │   ├── green_mask_gaussian_intersection.tif
    │   └── threshold_report.csv
    └── evaluation/
        └── metrics.csv
```

---

## Method Overview

### UGS-OVSS

UGS-OVSS uses open-vocabulary semantic segmentation to extract initial urban green space regions without training on manually annotated urban green space samples. It constructs both true-color and false-color inputs from multispectral imagery. The true-color branch preserves natural visual context, while the false-color branch highlights vegetation using the strong near-infrared reflectance of vegetation.

### Dual-branch Fusion

The true-color and false-color OVSS results are fused using spatial intersection. A pixel is retained as urban green space only when both branches classify it as green.

```text
Fused OVSS = OVSS_true_color ∩ OVSS_false_color
```

This strategy helps reduce false positives caused by spectrally similar urban objects, such as red roofs and mixed pixels.

### SVIM

SVIM uses the fused OVSS result as a semantic prior to guide vegetation index thresholding. It automatically estimates a city-adaptive threshold from the vegetation index distributions of foreground and background samples. The final output is a refined pixel-level urban green space map.

---

## Evaluation

If validation points are provided, UUGSMap reports commonly used accuracy metrics:

- Overall Accuracy
- Kappa
- Precision
- Recall
- F1-score
- IoU

The results are saved to:

```text
outputs/city_name/evaluation/metrics.csv
```


## Notes

- The full UGS-OVSS inference requires a GPU environment.
- If users already have OVSS prediction results, they can skip the OVSS inference step and directly run fusion and SVIM.
- If users only want to apply SVIM, they only need a vegetation index GeoTIFF and a fused OVSS GeoTIFF.
- Large city-scale images should be cropped into tiles before OVSS inference.

---

## Citation

If you use this code or find it useful, please cite our paper:

```bibtex
@article{uugsmap2026,
  title   = {UUGSMap: Training-Free Large-Scale Urban Green Space Mapping via Open-Vocabulary Semantic Segmentation and Vegetation Spectral Priors},
  author  = {Kang Zheng},
  year    = {2026}
}
```

---

## Acknowledgements

This project builds on recent progress in open-vocabulary semantic segmentation, vision-language models, and remote sensing image analysis. We thank the developers of the related open-source projects.

---

## License

This project is released under the MIT License. See `LICENSE` for more details.
