# Blade performance surrogate

Surrogate models that predict compressor-blade aerodynamic performance (scalars and surface
fields) from 3D blade geometry and operating conditions. The first dataset is Safran's
**Rotor37**. See [`reports/EDA.md`](reports/EDA.md) for the exploratory analysis.

## Data: Rotor37

- **Source:** Safran Tech, *Rotor37: a 3D CFD RANS dataset under geometrical variations of a
  compressor blade*, licensed **CC-BY-SA 4.0**. This project uses the PLAID-format archive
  `Rotor37.tar` from Zenodo: <https://zenodo.org/records/14840190>. A newer parquet version is on
  Hugging Face (`PLAID-datasets/Rotor37`), but the code here reads the Zenodo/PLAID 0.1 layout.
- **Reference:** F. Casenave, B. Staber, X. Roynard, *MMGP: a Mesh Morphing Gaussian
  Process-based machine learning method for regression of physical problems under
  non-parameterized geometrical variability*, [arXiv:2305.12871](https://arxiv.org/abs/2305.12871)
  (§4.1, Appendix A.1).

Data is **never committed**: `data/` is gitignored. To set it up:

```bash
mkdir -p data/raw
# download Rotor37.tar from the Zenodo record above into data/raw/, then:
tar -xf data/raw/Rotor37.tar -C data/raw
# expected: data/raw/dataset/{infos.yaml,samples/} and data/raw/problem_definition/{problem_infos.yaml,split.csv}
```

## Environment

Python 3.11, conda env `blade-surrogate`. `pyCGNS` (plaid's CGNS reader) has no pip wheel for
macOS arm64, so it is built against conda-forge HDF5:

```bash
conda create -n blade-surrogate -c conda-forge python=3.11 hdf5=2.2.0 pkg-config
conda activate blade-surrogate
export PKG_CONFIG_PATH=$CONDA_PREFIX/lib/pkgconfig
pip install -r requirements.txt
```

`pyplaid==0.1.15` is pinned on purpose. plaid ≥ 1.0 (now published as `plaid`) removed the
`plaid.containers.dataset` API that this on-disk format uses.

## Running the EDA

```bash
python scripts/inspect_and_check.py   # inspect + structural checks -> reports/checks.json
python -m src.data.rotor37            # -> data/processed/rotor37_train.npz, rotor37_grid.npz, splits.json (~1.5 min)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
                                      # -> reports/figures/*.png, reports/eda_summary.json
```

## Layout

```
src/data/rotor37.py           loader: numpy + plaid (raw read only); load_train_npz and
                              structured_grid (133x216 O-grid + 13x97 tip cap) need numpy only
scripts/inspect_and_check.py  Step 2/3 inspection and sanity checks
notebooks/01_eda.ipynb        EDA figures and statistics
reports/                      EDA.md, figures/, checks.json, eda_summary.json
data/                         raw/ and processed/ (gitignored)
```

`data/processed/splits.json` holds a fixed 700/150/150 train/val/held-out split (seed 42) of
the 1,000 training samples, plus the official nested training subsets (`train_8` … `train_1000`)
and those subsets restricted to `train`. The 200 official test samples are a benchmark with
hidden outputs. They are used only to check structure.
