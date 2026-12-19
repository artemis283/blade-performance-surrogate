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
| Mesh | blade surface only, **29,773 nodes, 29,664 QUAD_4 elements** (no triangles), identical in every sample. Stored as unstructured, but it is one structured block: a **133 × 216 O-grid** plus a **13 × 97 tip cap** ([details](#1-mesh-structure-a-structured-grid-inside-the-unstructured-mesh)) |
| Input scalars (2) | `Omega` 1,620–1,800 rad/s; `P` 358.8–376.7 kPa |
| Input fields (3) | `NormalsX/Y/Z`: unit outward normals at each node |
| Output scalars (3) | `Massflow` 18.0–20.8 kg/s; `Compression_ratio` 1.83–2.12; `Efficiency` 0.846–0.891 |
| Output fields (3) | `Pressure` (Pa), `Temperature` (K), `Density` (kg/m³), at each node |
| Coordinates | metres; x = axial, y and z span the radial/tangential plane. Radius √(y²+z²) runs from 0.178 m (hub) to 0.252 m (tip) |
| Blade size | aerofoil **chord ≈ 56.1 mm** (55.8 mm at mid-span), aerofoil **span ≈ 63.5 mm**. Bounding box: axial ≈ 46 mm, radial ≈ 74 mm (includes the hub skirt) |
| Shape variation | per-node RMS displacement 0.23–0.78 mm (median 0.49 mm), which is **0.87% of chord** (max 1.39%) or 0.77% of span. The largest single displacement is 2.2 mm (4.0% of chord). |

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
- **One efficiency is missing, and the remaining one is undefined.** The release has a single
  `Efficiency`, and neither the files nor the documentation say whether it is isentropic or
  polytropic. See [§5](#5-what-is-efficiency) for the sources checked. The paper's η and γ scores
  therefore can't be compared like-for-like.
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
| 12 | ![](figures/12_mesh_structured_grid.png) | The recovered 133 × 216 O-grid on the mean blade (every 6th ring and every 12th grid line). Orange marks the aerofoil limits (rings 27 and 100), and blue marks grid line j = 0 (trailing edge). |
| 13 | ![](figures/13_fields_unwrapped_2d.png) | Pressure and temperature of sample 900 reshaped with `field[ogrid]` into a 133 × 216 image. The leading-edge stagnation (j ≈ 105–120), the suction-side shock and the tip leakage on the tip face are all visible. |
| 14 | ![](figures/14_node_correspondence.png) | Left: node displacements are 0–3% of chord and mostly tangential (the mesh stretches). Right: each node's arc-length position varies by under 0.16 grid cells, so node *i* is the same point on the grid in every sample. |
| 15 | ![](figures/15_outputs_vs_operating_conditions.png) | Each output against `Omega` and `P`. |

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

## Follow-up analyses

### 1. Mesh structure: a structured grid inside the unstructured mesh

**The elements are all quads.** All 29,664 elements are QUAD_4, and there are no triangles.

**The mesh can be reshaped into 2D arrays.** It is stored as unstructured, but its topology is
one structured block:

- **Topology checks.** The surface is a topological disc (Euler characteristic V − E + F = 1)
  with a single open boundary: a loop of 216 nodes at the hub. Every interior node has valence 4
  except exactly 4 nodes with valence 3. Those are the corners of the tip cap.
- **O-grid, 133 × 216.** There are 133 closed rings of 216 nodes, wrapping around the blade.
  Ring k is the set of nodes at graph distance k from the hub boundary. Each node in ring k has
  exactly one neighbour in ring k+1, so the "up" direction defines grid lines j running from hub
  to tip.
- **Tip cap, 13 × 97.** A rectangle whose perimeter is ring 132 (2·(13+97) − 4 = 216 nodes) and
  whose corners are the 4 valence-3 nodes. Its 11 × 95 interior nodes are the only nodes outside
  the O-grid.
- **Exact accounting.** 133·216 + 11·95 = 29,773 nodes and 132·216 + 12·96 = 29,664 quads. The
  reconstruction reproduces **every element of the connectivity**. The ordering is identical
  whichever sample is used as the reference, because the topology is shared.

**Ordering** (`src.data.rotor37.structured_grid`; the index arrays are saved to
`data/processed/rotor37_grid.npz`):

| Array | Meaning |
|---|---|
| `ogrid[k, j]`, shape (133, 216) | node index of ring k (0 = hub boundary), position j around the ring. j = 0 is the trailing edge at the hub (max x). j ≈ 0–105 runs along the **+z (suction) side**, the leading edge sits at j ≈ 103–107, and j ≈ 108–215 returns along the −z (pressure) side. The ring is periodic (j = 215 neighbours j = 0). |
| rings 0–26 | **hub skirt/fillet**: normals point mostly radially (mean \|n·r̂\| ≈ 0.85) |
| rings 27–100 (74 rings) | **aerofoil surface** (mean \|n·r̂\| < 0.3) |
| rings 101–132 | **tip face**: normals turn radially outward (\|n·r̂\| up to 0.97) |
| `cap[a, b]`, shape (13, 97) | the rest of the tip face. Its perimeter equals ring 132. |

So any nodal quantity becomes a 2D image with `field[ogrid]`, as in figure 13. **Comparison with
the Rolls-Royce 1D-CNN baseline (101 × 300 ordered points):** the aerofoil alone is **74 span
rings × 216 chordwise points**, or 133 × 216 including the hub skirt and tip face. The chordwise
direction is closed (periodic), and the grid is clustered near the tip edge and the hub fillet
rather than uniform. Matching a 101 × 300 layout would need resampling along the grid lines by
arc length. That is straightforward because the (k, j) parametrisation is fixed.

### 2. Node correspondence

**Node *i* is at the same position on the blade in every sample, in the grid-parameter sense
that PCA needs. It is not always at the same physical point.**

- **The displacement from the mean shape is small:** mean 0.44 mm (0.78% of chord), 99th
  percentile 1.33 mm (2.4%), maximum 2.2 mm (4.0%).
- **Most of that displacement slides along the surface.** Only 25% of the squared displacement
  is normal to the surface, which is the part that changes the shape. The other 75% is
  tangential, because the mesh is regenerated on each shape. For example, the mid-span chord
  varies from 53.3 to 58.1 mm, so the grid stretches with it. As a result, the nearest mean-shape
  node is node *i* itself for only 26% of nodes.
- **The parametric position is almost fixed.** On the aerofoil rings, the standard deviation
  across samples of each node's arc-length position is a median **0.02 grid cells** (max 0.09)
  chordwise and 0.03 cells (max 0.15) spanwise.

So node *i* always sits at the same (k, j) grid location, at the same fraction of the way around
and up the blade. PCA on the raw coordinates is valid. The tangential sliding is part of what the
geometry modes encode (chord and span stretching), so it is not noise.

### 3. Size of the geometric variation

| Quantity | Value | Relative to blade size |
|---|---|---|
| Mean chord (aerofoil rings) | 56.1 mm | – |
| Aerofoil span (ring 27 to ring 100, mean radius) | 63.5 mm | – |
| Mid-span chord across samples | 55.8 ± 0.89 mm (53.3–58.1) | ±1.6% (std) |
| Aerofoil span across samples | 63.5 ± 0.10 mm | ±0.15% |
| Per-node RMS displacement | median 0.49 mm, max 0.78 mm | 0.87% / 1.39% of chord; 0.77% / 1.23% of span |
| Single-node displacement | mean 0.44 mm, p99 1.33 mm, max 2.23 mm | 0.78% / 2.4% / 4.0% of chord |
| Best-fit rigid rotation | median 0.41°, max 1.04° | – |

The variations are about 1% of blade size, which the paper calls "moderate". Even so, geometry
explains a large share of the efficiency variance (§4).

### 4. Operating conditions vs geometry

**Ranges:** `Omega` is 1,620.1–1,799.9 rad/s (mean 1,710) and `P` is 358.8–376.7 kPa (mean
367.75). Both are exactly uniform: a Latin hypercube with 1,000 evenly spaced levels.

![](figures/15_outputs_vs_operating_conditions.png)

*Each output against `Omega` and `P`. Massflow and compression ratio follow `Omega` tightly,
while efficiency is diffuse against both.*

**Validation R²** (ordinary least squares, fitted on `train` (700) and scored on `val` (150);
geometry is represented by 32 PCA modes fitted on `train`):

| Features | Massflow | Compression_ratio | Efficiency |
|---|---|---|---|
| Omega, P (linear) | 0.949 | 0.951 | 0.455 |
| Omega, P (quadratic) | 0.960 | 0.961 | 0.572 |
| Omega, P (cubic) | 0.960 | 0.962 | 0.561 |
| geometry only (32 PCs) | −0.02 | −0.01 | 0.398 |
| Omega, P linear + 32 PCs | 0.977 | 0.978 | 0.804 |
| Omega, P cubic + 32 PCs | **0.990** | **0.991** | **0.906** |

**Answer: it depends on the output.**
- **Massflow and compression ratio are dominated by the operating conditions.** `Omega` and `P`
  alone reach R² 0.96, which is about 97% of what the combined model explains. Geometry adds the
  last 3 points (0.96 → 0.99).
- **Efficiency depends on both, roughly equally.** Operating conditions alone give 0.56, geometry
  alone 0.40, and the two together 0.91. That is only about 62% from the operating conditions.
- The rest of the efficiency variance is probably nonlinear geometry effects that a linear model
  on PCA modes misses.

### 5. What is "Efficiency"?

**Not defined anywhere I could find.** Sources checked:

- **PLAID benchmarks page** ([plaid-lib.readthedocs.io](https://plaid-lib.readthedocs.io/en/latest/plaid_benchmarks.html)):
  lists Rotor37 and its score, but does not mention the efficiency at all.
- **Hugging Face dataset card** ([PLAID-datasets/Rotor37](https://huggingface.co/datasets/PLAID-datasets/Rotor37)):
  names `Efficiency` only in a code example (`['Massflow', 'Compression_ratio', 'Efficiency']`)
  and says "Outputs of interest are 3 scalars and 3 fields". It gives no definition.
- **Zenodo record** ([14840190](https://zenodo.org/records/14840190)): "3 scalars and 3 fields",
  with no names or definitions. It refers to the MMGP paper.
- **PLAID datasets page** ([plaid-lib.github.io/datasets](https://plaid-lib.github.io/datasets))
  and the **Rotor37 benchmark Space**
  ([PLAIDcompetitions/Rotor37Benchmark](https://huggingface.co/spaces/PLAIDcompetitions/Rotor37Benchmark)):
  no description.
- **MMGP paper** (§4.1, Table 1): defines *both* an isentropic efficiency η and a polytropic
  efficiency γ, but the release contains only one of them.

**Conclusion:** it is undefined. It could be either, and the data alone can't tell them apart,
because that would need the total-temperature ratio, which isn't provided. At this pressure ratio
the two definitions are close. For π = 2 and γ = 1.4, an isentropic 0.870 corresponds to a
polytropic 0.882, about 1 point higher. So this matters for comparing with the paper, not for
modelling. Report it as
"Efficiency (isentropic or polytropic; unspecified by the dataset)".

## Processed data and splits

- `data/processed/rotor37_train.npz` (1.07 GB, float32 arrays). It contains `points`
  (1000, 29773, 3), `normals` (1000, 29773, 3), `fields` (1000, 29773, 3) ordered
  [Density, Pressure, Temperature], `input_scalars` (1000, 2), `output_scalars` (1000, 3),
  `connectivity` (29664, 4) (0-based, shared by all samples), `sample_ids`, and the name arrays.
  It loads with numpy alone.
- `data/processed/rotor37_grid.npz` contains `ogrid` (133, 216) and `cap` (13, 97), the node
  indices of the structured layout (§1). Use `points[:, ogrid]` to get (n, 133, 216, 3).
- `data/processed/splits.json` contains:
  - the fixed **700 / 150 / 150** `train`/`val`/`heldout` partition of ids 0–999 (seed 42);
  - `nested_training_sets`, the official PLAID subsets;
  - `nested_training_sets_within_train`, each official subset intersected with `train`.

  The official subsets ignore the random partition. For example, 2 of the 8 `train_8` samples fall
  in `heldout`. Use the `within_train` variant (sizes 6/11/21/44/86/172/354/700, still nested) for
  local learning curves that never touch val or held-out.

## Implications for modelling

1. **Efficiency is the hard target, and geometry is needed to explain it.** Operating conditions
   alone (even cubic) reach R² 0.96 for massflow and compression ratio but only 0.56 for
   efficiency. Adding 32 geometry PCs raises efficiency to 0.91 (§4). This matches the paper,
   where efficiency had the worst Q² for the GNN baselines. Report per-target metrics, and don't
   let the "easy" targets hide efficiency performance. A model also needs a nonlinear operating
   point term, not just a linear one.
2. **The targets are not strongly skewed.** Skews are −0.35 (massflow), −0.18 (compression ratio)
   and −0.14 (efficiency), so no log or other transform is needed. Plain standardisation is enough.
   The ranges are narrow (efficiency spans only 0.045), so a model that predicts the mean already
   has a small absolute error. Use relative metrics such as RRMSE and Q² (as in the paper) or R²,
   not MAE alone.
3. **25–32 geometry modes are enough.** 25 PCA modes capture 99.9% of shape variance, and the
   linear baseline stops improving after 32. A "PCA coefficients + Omega + P → scalars" model
   (GP, MLP or gradient boosting) is the obvious first baseline. The paper also used 32 modes.
4. **Fixed, structured topology makes things simpler.** Node *i* is the same (k, j) grid point
   in every sample (§2), so we can work directly on per-node arrays: PCA of fields, node-wise
   MLPs, or a GNN with one shared graph. Because the mesh is a 133 × 216 O-grid (§1), **2D CNNs
   also work directly** on `points[ogrid]` and `fields[ogrid]`, periodic in j. The aerofoil-only
   74 × 216 block is the analogue of the Rolls-Royce 101 × 300 layout. MMGP's mesh-morphing step
   isn't needed for this dataset. That conclusion may not carry over to other blade datasets.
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
