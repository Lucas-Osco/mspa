# MSPA: Morpho-Spectral Projection Analysis

[![arXiv (1D MSPA)](https://img.shields.io/badge/arXiv-2611.24599-b31b1b.svg)](https://arxiv.org/abs/2611.24599)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23890723.svg)](https://doi.org/10.5281/zenodo.23890723)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn compatible](https://img.shields.io/badge/scikit--learn-compatible-orange.svg)](https://scikit-learn.org/)

<!-- Uncomment once the MSPA-Image preprint is posted on arXiv:
[![arXiv (MSPA-Image)](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
-->

**Morpho-Spectral Projection Analysis (`MSPA`)** is a family of supervised, physics-informed dimensionality reduction operators for reflectance spectroscopy and hyperspectral imaging across the **VNIR–SWIR (350–2500 nm)** optical domain.

Standard dimensionality reduction methods (`PCA`, `MNF`, `PLS-DA`, `mRMR`) are **wavelength-permutation invariant**: shuffling band order leaves their projections unchanged, discarding local absorption slope and concavity. `MSPA` preserves sequential spectral geometry through gap-aware Savitzky–Golay derivatives, local radiative sub-window eigenmodes, Fisher-weighted shrinkage canonical axes, and continuum-removed biophysical descriptors, while adhering to the `scikit-learn` (`fit` / `transform`) API.

---

## Interactive Google Colab Demos

Test both operators directly in your browser without local installation:

* **1D Plant Spectroscopy (`MSPA`):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lucas-Osco/mspa/blob/main/MSPA_Colab_Tutorial.ipynb) **[Launch `MSPA_Colab_Tutorial.ipynb`](https://colab.research.google.com/github/Lucas-Osco/mspa/blob/main/MSPA_Colab_Tutorial.ipynb)** — Foliar reflectance spectra, permutation-invariance test, structure loadings, Kneedle `auto` mode, and CV ablation.
* **3D Hyperspectral Imagery (`MSPAImage`):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lucas-Osco/mspa/blob/main/MSPA_Image_Colab_Tutorial.ipynb) **[Launch `MSPA_Image_Colab_Tutorial.ipynb`](https://colab.research.google.com/github/Lucas-Osco/mspa/blob/main/MSPA_Image_Colab_Tutorial.ipynb)** — Public AVIRIS hyperspectral cube, spatially disjoint blocks, 16-channel visual anatomy, `MSPA-Image` vs. `PCA` coherence, classification maps, and GeoTIFF export.

---

## Operators at a Glance

| Operator | File | Input | Best Suited For | Paper |
| :--- | :--- | :--- | :--- | :--- |
| **`MSPA`** | [`mspa.py`](mspa.py) | 1D spectra `(N, D)` | Proximal leaf/canopy spectroscopy, `scikit-learn` pipelines, Tabular Foundation Models | [arXiv:2611.24599](https://arxiv.org/abs/2611.24599) |
| **`MSPAImage`** | [`mspa_image.py`](mspa_image.py) | Image cubes `(H, W, D)` or `(N, D)` | UAV, airborne, and orbital HSI classification, PyTorch/DL front-ends, dense segmentation, GIS GeoTIFF export | Preprint coming soon |

Both operators adapt automatically to sensor spectral coverage (VNIR-only or VNIR–SWIR) and detect excised atmospheric water-vapor gaps directly from the wavelength vector.

---

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/Lucas-Osco/mspa.git
```

For georeferenced GeoTIFF export in `MSPAImage`, also install `rasterio`:

```bash
pip install rasterio
```

Alternatively, copy [`mspa.py`](mspa.py) or [`mspa_image.py`](mspa_image.py) directly into your project (core dependencies: `numpy`, `scipy`, `scikit-learn`, `pandas`).

---

## Quick Start: `MSPAImage` (Hyperspectral Image Cubes)

### 1. Classical Machine Learning (with Guided Edge-Preserving Filtering)

Enable guided edge-preserving filtering (`spatial_mode="epf"`, default radius `r=2`) to reduce intra-parcel speckle without blurring object borders. Use `n_components="auto"` for automatic Kneedle dimensionality estimation, or a fixed budget (`K = 4, 8, 16, 32, 64`).

```python
import numpy as np
from sklearn.svm import SVC
from mspa_image import MSPAImage

# cube: (H, W, D) hyperspectral image; y_train_map: (H, W) with 0 = unlabeled
# wavelengths: 1D array of band centers in nm (or micrometers; auto-converted)
mspa = MSPAImage(
    n_components="auto",     # or fixed int (e.g., 16, 32)
    wavelengths=wavelengths,
    spatial_mode="epf",      # guided edge-preserving filter (r=2, RF=4 px)
    spatial_radius=2,
)

# Fit strictly on labeled training pixels, then project the entire cube inductively
mspa.fit(cube, y_train_map)
Z_cube = mspa.transform(cube)  # (H, W, K*)

# Inspect physical channel names and originating modules
print(mspa.get_variable_catalog().head(10))

# Train any scikit-learn classifier on projected pixels
train_mask = y_train_map > 0
clf = SVC(C=10.0, kernel="rbf", class_weight="balanced").fit(
    Z_cube[train_mask], y_train_map[train_mask]
)
```

### 2. Deep Learning & Dense Segmentation Front-End (Pixel-Pure Mode)

When feeding convolutional networks, Vision Transformers, or UNet decoders, **disable spatial filtering (`spatial_mode="none"`)** to avoid double smoothing and compress raw cubes offline to `16` (or `32`) channels before GPU ingestion:

```python
mspa_dl = MSPAImage(
    n_components=16,         # ~90% compression; use 32 for >16 classes
    wavelengths=wavelengths,
    spatial_mode="none",     # pixel-pure: let CNN/ViT spatial layers learn edges directly
)

mspa_dl.fit(cube_train, y_train_map)
Z_train = mspa_dl.transform(cube_train)  # (H, W, 16) -> feed to PyTorch DataLoader
Z_test  = mspa_dl.transform(cube_test)   # strictly inductive projection
```

### 3. Direct GeoTIFF Export for GIS Workflows

Export physically labeled multiband and/or single-band GeoTIFF rasters (plus a CSV channel catalog) while preserving the source CRS, geotransform, and flight-line nodata mask:

```python
# Option A: Export an already projected cube Z_cube (H, W, K)
mspa.export_geotiff(
    Z_cube,
    out_path="outputs/scene_mspa.tif",
    reference_tif="data/scene_raw.tif",
    mode="both",  # "multiband", "singleband", or "both"
)

# Option B: One-line operational projection directly from an input GeoTIFF
mspa.transform_geotiff(
    input_tif="data/scene_raw.tif",
    out_path="outputs/scene_mspa.tif",
    mode="both",
)
```

---

## Quick Start: `MSPA` (1D Proximal Plant Spectroscopy)

```python
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from mspa import MSPA, generate_synthetic_vegetation_spectra

# Synthetic foliar reflectance spectra (400-2500 nm, D = 2,101 bands)
X_df, y, wavelengths = generate_synthetic_vegetation_spectra(n_samples=450, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X_df, y, test_size=0.2, stratify=y, random_state=42
)

# Plug directly into a leak-free scikit-learn Pipeline
pipe = Pipeline([
    ("mspa", MSPA(n_components="auto")),   # or fixed int (default: 64)
    ("svm", SVC(C=1.0, kernel="rbf", random_state=42)),
])
pipe.fit(X_train, y_train)
print("Test Accuracy:", pipe.score(X_test, y_test))

# Export labeled DataFrame and inspect variable metadata
df_mspa = MSPA(n_components=64).set_output(transform="pandas").fit_transform(X_train, y_train)
print(df_mspa.columns[:5].tolist())
```

---

## Key Parameters

| Parameter | Operator | Default | Description |
| :--- | :--- | :--- | :--- |
| `n_components` | Both | `64` (`MSPA`) / `16` (`MSPAImage`) | Target channel count (`int`) or `"auto"` for autonomous Kneedle estimation. |
| `wavelengths` | Both | `None` | Band centers in nm (auto-parsed from `DataFrame` columns in `MSPA`; micrometers auto-converted to nm in `MSPAImage`). |
| `spatial_mode` | `MSPAImage` | `"epf"` | `"epf"` (guided edge-preserving filter for classical ML), `"none"` (pixel-pure for DL), `"ms_epf"`, or `"gaussian"`. |
| `spatial_radius` | `MSPAImage` | `2` | Guided filter radius $r$ (exact spatial receptive-field radius $= 2r = 4$ px). |
| `sg_width_nm` | `MSPAImage` | `35.0` | Target physical span (nm) for adaptive Savitzky–Golay differentiation (with `sg_min_bands=9` floor). |
| `selection_mode` | `MSPAImage` | `"hybrid_mrmr"` | Compaction rule for compact budgets: `"hybrid_mrmr"` (locks leading canonical backbone first), `"mrmr"`, or `"fisher"`. |
| `bio_gating` | `MSPAImage` | `"additive"` | Vegetation gate integration in Module 1: `"additive"` (default), `"none"`, or `"soft"`. |
| `max_fit_samples` | `MSPAImage` | `25000` | Stratified pixel subsample cap used solely during `fit` on large scenes (`transform` projects 100% of pixels). |
| `shrinkage` | Both | `0.35` | Trace-normalized isotropic covariance shrinkage $\gamma \in (0, 1]$ in Module 3. |

---

## Citation

If you use `MSPA` or `MSPA-Image` in your research, please cite the corresponding paper:

```bibtex
@misc{mspa,
  title         = {Morpho-Spectral Projection Analysis (MSPA) for Plant Spectroscopy},
  author        = {Lucas Prado Osco and Marcelo Santos da Silva and Filipe Vieira Silva and Liang Zhao and Ana Paula Marques Ramos and Ednaldo Jos{\'e} Ferreira and Roberto Dantas de Medeiros and Amaury Burlamaqui Bendahan and Lucio Andr{\'e} de Castro Jorge},
  year          = {2026},
  eprint        = {2611.24599},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.24599}
}
```

```bibtex
@misc{mspa-image,
  title  = {Morpho-Spectral Projection Analysis (MSPA-Image): Physics-Informed Dimensionality Reduction for Hyperspectral Land-Cover and Vegetation Mapping},
  author = {Lucas Prado Osco and Marcelo Santos da Silva and Liang Zhao and Ana Paula Marques Ramos and Ednaldo Jos{\'e} Ferreira and Amaury Burlamaqui Bendahan and Lucio Andr{\'e} de Castro Jorge},
  year   = {2027},
  note   = {Submitted manuscript; arXiv preprint forthcoming.}
}
@misc{mspa-image,
  title         = {Morpho-Spectral Projection Analysis (MSPA-Image): Physics-Informed Dimensionality Reduction for Hyperspectral Land-Cover and Vegetation Mapping},
  author        = {Lucas Prado Osco and Marcelo Santos da Silva and Liang Zhao and Ana Paula Marques Ramos and Ednaldo Jos{\'e} Ferreira and Amaury Burlamaqui Bendahan and Lucio Andr{\'e} de Castro Jorge},
  year          = {2027},
  eprint        = {},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {}
}
```

---

## License

Released under the [MIT License](LICENSE).
