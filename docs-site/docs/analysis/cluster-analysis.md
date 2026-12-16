# Cluster Analysis

!!! warning "Beta feature"
    Cluster Analysis is currently in beta. Results should be interpreted with care, and the interface may change in future releases. It is intended for simulations with internal sites (not just surface particles), and clustering can be slow or make the application unresponsive when there are many points.

Cluster Analysis groups particle coordinates from XYZ simulation files into spatially connected clusters, helping identify how different particle types are distributed and mixed throughout a crystal. It can also profile the crystal radially from its origin and estimate porosity.

Open it with the **Clusters (beta)** button in the analysis panel. The button becomes available once a folder containing XYZ files is loaded.

---

## How clustering works

Two points are neighbours if they are within the **neighbour radius (ε)** of each other. Neighbours are found with a KDTree, and clusters are the connected components of that neighbour graph. Components smaller than the **minimum cluster size** are labelled as noise (`-1`).

The same neighbour search gives each particle a **coordination number**: how many other particles lie within ε. Coordination numbers are always computed on the full particle set, even when downsampling.

---

## Files to analyse

| Option | Description |
|--------|-------------|
| Current file only (default) | Analyse the simulation shown in the viewer. Results are used for colouring and the radial/S₂ outputs; `cluster_analysis.csv` is not written. |
| All files in folder | Analyse every XYZ file in the loaded folder and write `cluster_analysis.csv`. |

**Ratios only (skip clustering)** computes particle-type count ratios without running the clustering step. It is fast and useful when you only need the relative proportions of each particle type.

---

## KDTree connectivity parameters

| Parameter | Description |
|-----------|-------------|
| Neighbour radius (ε) | Maximum distance between two points for them to be neighbours. In standard-deviation units when **Standardise coordinates** is on. |
| Minimum cluster size | Smallest connected component kept as a cluster; smaller ones are noise. |
| Frame index (−1 = last) | Which frame of each XYZ file to analyse (`-1` = last, `0` = first). If this differs from the frame on screen, point counts may not match and the colour override is skipped. |
| Standardise coordinates | Rescale coordinates to zero mean and unit variance before clustering. Changes the units of ε. |
| Downsample fraction | Fraction of particles to keep before clustering (`1.0` = all). |

---

## Radial profile

Tick the **Radial Profile** group to write `radial_analysis.csv`: point density, and the proportion of points at each coordination number and energy level, in shells of increasing distance from the origin. Coordination and energy come from the site-analysis metadata.

| Option | Description |
|--------|-------------|
| Radial bins | Number of shells from the origin. |
| Source | **XYZ point cloud**, or **Checkpoint grid**, which expands the checkpoint grid instead. Checkpoint mode needs a structure file loaded and skips clustering. |
| a-axis length | Lattice *a* length in Å. XYZ coordinates are in units of *a*, so with this set, radial and S₂ lengths are reported in nm. Filled in from the structure file or **Set Lattice Parameters**; without it, lengths stay in XYZ units. The checkpoint source always reports nm. |
| Include interior (middle) cells | Checkpoint source only: expand the full grid rather than just the surface cells. Slower and much larger. |

### Two-point correlation S₂ (porosity)

XYZ source only. The points are voxelised and the solid-phase two-point correlation is computed in each radial shell. This adds porosity and correlation-length (ξ) columns to `radial_analysis.csv` and writes the full S₂(r) curves to `two_point_correlation.csv`. ξ describes how far a pore stays correlated, i.e. its extent.

| Option | Description |
|--------|-------------|
| S₂ pore definition | **Enclosed**: voids sealed off by solid. **Open**: voids connected to the outside but inside the crystal envelope. **Both**: report both; enclosed + open ≈ total porosity. |
| S₂ voxel size | Voxel edge length. **Auto** uses 1.5× the median nearest-neighbour spacing. Pores smaller than one voxel are not resolved. |
| S₂ max lag | Largest separation *r* for S₂(r). **Auto** uses 20 voxels. |
| Export S₂ voxels (XYZ) | Write `<file>_s2_voxels.XYZ` with every voxel inside the crystal envelope, typed 1 = solid, 2 = enclosed pore, 3 = open pore. |

---

## Colouring the viewer

After a run, choose how to colour the current simulation and press **Apply Colour**:

- **None**
- **Cluster membership**: one colour per cluster
- **Coordination number**: coloured with the selected colormap

**Show Analysis Data** lists the coordination numbers and cluster labels for the current file. Use it to check why a colour override is not appearing.

---

## What it computes

**Global statistics** (`global_` prefix):

| Metric | Description |
|--------|-------------|
| `n_clusters` | Number of clusters found |
| `avg_size`, `max_size`, `size_std` | Cluster size statistics (points per cluster) |
| `noise_frac` | Fraction of points not assigned to any cluster |

**Per particle type** (`type<N>_` prefix): the same five metrics, for clusters of that type only.

**Mixed clusters:**

| Metric | Description |
|--------|-------------|
| `mixed_cluster_frac` | Fraction of clusters containing more than one particle type |
| `avg_types_per_cluster` | Mean number of distinct particle types per cluster |

**Coordination:** `CN_mean`, `CN_std`, `CN_min`, `CN_max`.

**Particle-type ratios:** `type<N>_ratio` (share of all particles) and `type<i>_to_type<j>_ratio`.

---

## Output

Each run creates a time-stamped folder, `crystalaspects/<YYYYMMDD-HHMMSS>/`, inside the loaded folder:

| File | Written when |
|------|--------------|
| `cluster_analysis.csv` | **All files in folder** is selected. One row per simulation; merged with the summary file when one is present. |
| `radial_analysis.csv` | **Radial Profile** is ticked. |
| `two_point_correlation.csv` | **S₂** is ticked. |
| `<file>_s2_voxels.XYZ` | **Export S₂ voxels** is ticked. |

---

## Notes

- Cancellation takes effect at the next checkpoint (typically the start of each file), so there may be a short delay before the task stops. Use **Tools → Active Threads** to cancel a running analysis.
- For large datasets, lower the **Downsample fraction** to reduce computation time.
- If coordinates span very different scales, enable **Standardise coordinates** to avoid bias in distance calculations.
