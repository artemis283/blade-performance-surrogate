# Rotor37: exploratory data analysis

**Dataset:** Safran Tech, *Rotor37: a 3D CFD RANS dataset under geometrical variations of a
compressor blade* (PLAID format, CC-BY-SA 4.0). Described in Casenave et al., *MMGP: a Mesh
Morphing Gaussian Process-based machine learning method for regression of physical problems
under non-parameterized geometrical variability*,
[arXiv:2305.12871](https://arxiv.org/abs/2305.12871) (§4.1, Appendix A.1).

**Reproduce:** `scripts/inspect_and_check.py` runs the structural checks (writes
`reports/checks.json`). `python -m src.data.rotor37` builds `data/processed/`.
`notebooks/01_eda.ipynb` makes every figure and `reports/eda_summary.json`.

**Scope:** every statistic below uses only the 1,000 official training samples (ids 0–999).
The 200 official test samples (ids 1000–1199) were opened only to confirm their structure,
because their outputs are hidden for benchmarking.

## Dataset summary

| Item | Value |
|---|---|
| Physics | 3D compressible steady RANS (elsA), NASA Rotor 37 transonic compressor blade |
| Samples | 1,000 train (ids 0–999) + 200 test (ids 1000–1199, outputs hidden) |
| Official training subsets | nested `train_8 ⊂ train_16 ⊂ … ⊂ train_500 ⊂ train_1000` |
| Mesh | blade surface only, unstructured, **29,773 nodes, 29,664 QUAD_4 elements**, identical in every sample |
| Input scalars (2) | `Omega` 1,620–1,800 rad/s; `P` 358.8–376.7 kPa |
| Input fields (3) | `NormalsX/Y/Z`: unit outward normals at each node |
| Output scalars (3) | `Massflow` 18.0–20.8 kg/s; `Compression_ratio` 1.83–2.12; `Efficiency` 0.846–0.891 |
| Output fields (3) | `Pressure` (Pa), `Temperature` (K), `Density` (kg/m³), at each node |
| Coordinates | metres; x = axial, y and z span the radial/tangential plane. Radius √(y²+z²) runs from 0.178 m (hub) to 0.252 m (tip) |
| Blade size | axial extent ≈ 46 mm, radial extent ≈ 74 mm |
| Shape variation | per-node RMS displacement 0.23–0.78 mm (median 0.49 mm), about 1% of the chord |

The files don't store units. I inferred them from the magnitudes and from NASA Rotor 37's design
point: 17,188 rpm ≈ 1,800 rad/s, 20.19 kg/s, and a pressure ratio of about 2.1. The paper only
calls `P` "an input pressure". At about 3.6 bar it is most likely the outlet back-pressure, but
that is unconfirmed.

## Step 3 checks

| Check | Result |
|---|---|
| Fields defined per node? | **Yes.** In all 1,200 samples every vertex field has length 29,773, equal to the node count. The files also store a cell-centred copy (29,664 values) of each field. The loader uses only the per-node values. |
| Fixed topology? | **Yes.** Every sample has 29,773 nodes (min = mean = max), 29,664 QUAD_4 elements and **byte-identical connectivity**. Only the node coordinates change between samples. |
| Missing values or NaNs? | **None.** There are no NaN or infinite values in coordinates, fields or scalars. Every training sample has all 5 scalars and all 6 fields. |
| Test samples have no outputs? | **Confirmed.** All 200 test samples contain only `Omega`, `P` and `NormalsX/Y/Z`. There are no output scalars or fields. |
| Nested training sets are nested? | **Confirmed.** `train_8 ⊂ 16 ⊂ 32 ⊂ 64 ⊂ 125 ⊂ 250 ⊂ 500 ⊂ 1000`. Each subset has exactly its nominal size. The test set does not overlap the training set. |
| Scalar and field counts vs the paper | **Different.** The paper (Table 1, §4.1) lists 4 output scalars (m, τ, isentropic η, polytropic γ) and 2 fields (T, P). This PLAID release, like the dataset card, has **3 scalars** (`Massflow`, `Compression_ratio`, `Efficiency`) and **3 fields** (adding `Density`). See the notes below. |

Notes on the count mismatch:
- **One efficiency is missing.** The release has a single `Efficiency`, and nothing in the files
  says whether it is isentropic or polytropic. The paper's η and γ scores therefore can't be
  compared like-for-like.
- **`Density` adds no information.** At every node of every training sample,
  P/(ρT) = 287.000 J/(kg·K) (std 1.3×10⁻⁵), which is the ideal-gas constant for air. So ρ is
  computed exactly from P and T, and the real number of independent output fields is 2, as the
  paper says.
- **Normals are additional inputs.** The release provides surface normals as input fields. The
  paper does not count them.
- **The node count doesn't vary.** The paper describes Rotor37 meshes as having "possibly
  different number of nodes". For this dataset the count is fixed.

## Figures

| | Figure | Caption |
|---|---|---|
| 1 | ![](figures/01_scalar_distributions.png) | `Omega` and `P` are exactly uniform (a Latin hypercube with one level every 0.18 rad/s and 17.9 Pa). The outputs have mild negative skew, and `Efficiency` is the closest to symmetric. |
| 2 | ![](figures/02_correlation_matrix.png) | `Massflow` and `Compression_ratio` are almost entirely driven by `Omega` (r ≈ 0.95–0.96). `Efficiency` correlates only moderately with anything. |
| 3 | ![](figures/03_pairplot.png) | `Massflow` vs `Omega` curves slightly at high speed, and `Efficiency` drops off once `Omega` exceeds about 1,750 rad/s. |
| 4 | ![](figures/04_surfaces_pressure.png) | Surface pressure for the lowest-efficiency (900), highest-efficiency (669) and two random samples (849, 635). The +z face is the low-pressure suction side, with a visible shock line. |
| 5 | ![](figures/05_surfaces_temperature.png) | Surface temperature for the same samples. The overall level rises toward the tip and with work input, and the shock is also visible. |
| 6 | ![](figures/06_geometry_std_on_mean_blade.png) | Per-node RMS displacement on the mean blade. Variation is largest along the leading and trailing edges and smallest mid-chord and near the hub. |
| 7 | ![](figures/07_geometry_std_profiles.png) | The same variation binned by span and by axial position. It peaks near both edges and has a minimum at about 45% of axial chord. |
| 8 | ![](figures/08_geometry_pca_explained_variance.png) | Geometry PCA. 9, 13, 17 and 25 modes capture 90%, 95%, 99% and 99.9% of the variance. The spectrum falls in steps, consistent with a low-dimensional generator. |
| 9 | ![](figures/09_geometry_pca_modes.png) | Magnitude of a 1σ displacement along the first 4 geometry modes. Mode 1 (41%) is a tip-region deformation, and mode 2 is concentrated near the hub. |
| 10 | ![](figures/10_geometry_pca_coefficients.png) | Standardised coefficients of geometry PCs 1–8. They are bounded and flatter than Gaussian (PC1 excess kurtosis −0.8), as expected from a space-filling design. |
| 11 | ![](figures/11_field_pca_explained_variance.png) | PCA of each output field. One mode captures 94% of Temperature, while Pressure and Density need about 38 modes for 99% and about 108 for 99.9%. |

### Geometry: scale and alignment

| Axis | Global min [m] | Global max [m] | Mean extent [mm] | Std of extent [mm] | Centroid std [mm] |
|---|---|---|---|---|---|
| x (axial) | −0.00167 | 0.04566 | 46.38 | 0.45 | 0.095 |
| y | 0.17610 | 0.25096 | 74.38 | 0.13 | 0.057 |
| z | −0.02698 | 0.02512 | 48.41 | 1.23 | 0.126 |

All blades sit in one common machine frame, with centroids within about 0.1 mm of each other.
They are not rigidly normalised, though: the best-fit rotation to the mean shape is 0.41° on
average (maximum 1.04°). A rigid translation-plus-rotation alignment would remove **25%** of the
positional variance. Most of the variation is in z (mean per-axis std 0.43 mm, against 0.18 mm in
x and 0.08 mm in y).

### Linear baseline (fit on `train`, scored on `val`)

R² on the validation split from ordinary least squares. The geometry PCs were fitted on the 700
`train` samples only.

| Features | Massflow | Compression_ratio | Efficiency |
|---|---|---|---|
| Omega, P | 0.949 | 0.951 | **0.455** |
| + 8 geometry PCs | 0.955 | 0.958 | 0.674 |
| + 32 geometry PCs | 0.977 | 0.978 | **0.804** |
| + 64 geometry PCs | 0.975 | 0.977 | 0.798 |

## Processed data and splits

- `data/processed/rotor37_train.npz` (1.07 GB, float32 arrays). It contains `points`
  (1000, 29773, 3), `normals` (1000, 29773, 3), `fields` (1000, 29773, 3) ordered
  [Density, Pressure, Temperature], `input_scalars` (1000, 2), `output_scalars` (1000, 3),
  `connectivity` (29664, 4) (0-based, shared by all samples), `sample_ids`, and the name arrays.
  It loads with numpy alone.
- `data/processed/splits.json` contains:
  - the fixed **700 / 150 / 150** `train`/`val`/`heldout` partition of ids 0–999 (seed 42);
  - `nested_training_sets`, the official PLAID subsets;
  - `nested_training_sets_within_train`, each official subset intersected with `train`.

  The official subsets ignore the random partition. For example, 2 of the 8 `train_8` samples fall
  in `heldout`. Use the `within_train` variant (sizes 6/11/21/44/86/172/354/700, still nested) for
  local learning curves that never touch val or held-out.

## Implications for modelling

1. **Efficiency is the hard target, and geometry is what explains it.** `Omega` and `P` alone
   give a linear R² of about 0.95 for massflow and compression ratio but only 0.45 for efficiency.
   Adding geometry PCs raises efficiency to 0.80. This matches the paper, where efficiency had the
   worst Q² for the GNN baselines. Report per-target metrics, and don't let the "easy" targets hide
   efficiency performance.
2. **The targets are not strongly skewed.** Skews are −0.35 (massflow), −0.18 (compression ratio)
   and −0.14 (efficiency), so no log or other transform is needed. Plain standardisation is enough.
   The ranges are narrow (efficiency spans only 0.045), so a model that predicts the mean already
   has a small absolute error. Use relative metrics such as RRMSE and Q² (as in the paper) or R²,
   not MAE alone.
3. **25–32 geometry modes are enough.** 25 PCA modes capture 99.9% of shape variance, and the
   linear baseline stops improving after 32. A "PCA coefficients + Omega + P → scalars" model
   (GP, MLP or gradient boosting) is the obvious first baseline. The paper also used 32 modes.
4. **Fixed topology makes things simpler.** Because node *i* is the same physical location in
   every sample, we can work directly on per-node arrays: PCA of fields, node-wise MLPs, or a GNN
   with one shared graph. MMGP's mesh-morphing step isn't needed for this dataset. That conclusion
   may not carry over to other blade datasets.
5. **Don't rigidly align the blades.** 25% of the shape variance is a rotation of up to about 1°.
   For a compressor blade that is a stagger-angle change, which matters aerodynamically, so it is
   part of the signal. Keep the absolute coordinates.
6. **Output fields:** temperature is mostly a single global level (one mode captures 94%). Pressure
   needs about 38 modes for 99%, mainly because of the shock. Predict ρ only through P/(287·T), or
   drop it, because it is exactly redundant.
7. **Inputs are uniform on a box.** Both the LHS over `Omega`/`P` and the bounded PC coefficients
   suggest the test samples come from the same design (test `Omega` and `P` were not analysed,
   only their presence confirmed). Extrapolation should not be a major concern for the official
   test set, but this is an assumption.

Some things were surprising: the paper/release mismatch (one efficiency missing, density added),
the exactly redundant density field, and the stepped PCA spectrum. The steps suggest the shapes
come from a parametric deformation with roughly 25–40 degrees of freedom.
