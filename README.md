# Endoscopic 3D reconstruction: implementation and ablation scripts

Code accompanying the ERG2081 Independent Study course report. This repository
contains **the implementation and the experiment scripts only**. The report
itself, its figures, and the paper-building tools are distributed separately.

The pipeline combines OneSLAM camera poses, Depth Anything V2 relative depth,
and a TSDF volume into a dense mesh. It is a controlled empirical study: the
`run_real*` variants change one factor at a time to isolate what improves
reconstruction quality (largest connected component 50.0% -> 89.0%).

## Contents

```
endoscope3d/        core package: camera model, masks, depth alignment,
                     TSDF fusion, meshing, I/O, CLI, self-test
cli_paths.py         shared command-line path settings
run_real3.py         early 55-frame reconstruction (not a report variant)
run_real4..9.py      six reconstruction variants (table below)
build_poses_pnp.py    PnP densification of the 55 keyframe poses to 220 frames
validate_pnp.py      PnP reprojection validation
check_pnp.py         PnP feasibility from the 2D/3D track files
check_poses_pnp.py   smoothness of the densified poses
check_scale.py       pose-scale / depth self-consistency
check_scale_drift.py inter-frame depth-scale drift statistics
check_semantic.py    disparity-vs-depth semantics of the depth maps
calib_scale.py       cross-frame consistency calibration (degenerate case)
calib_scale2.py       extended version of the above
final_diag.py        final diagnostics
verify_interp.py      interpolation sanity checks
evaluate_real6.py    cross-frame agreement (CFA) and structural metrics
eval8.py, eval9.py   metrics for the best / pose-only variants
compare_mesh.py      mesh comparison utilities
clean_mesh.py         component filtering / viewer
```

## Requirements and installation

Python 3.10 or newer:

```
pip install -r requirements.txt
```

The package depends only on the libraries listed there. The synthetic
self-test needs no input data at all:

```
python -m endoscope3d.cli selftest
```

## Paths

No absolute path is hard-coded. All scripts share `cli_paths.py`, which accepts
flags or environment variables:

```
python cli_paths.py --help
python run_real8.py --help
```

| Flag | Environment variable | Meaning |
|---|---|---|
| `--work-dir` | `ENDO_WORK_DIR` | directory holding `oneslam_2out/` and `out_real*/` |
| `--data-root` | `ENDO_DATA_ROOT` | DAv2 tree: `data/3/image/`, `outputs/3_npy/`, `data/poses_*.txt` |
| `--paper-dir` | `ENDO_PAPER_DIR` | paper tree (not needed to run the code) |
| `--image-dir` | `ENDO_IMAGE_DIR` | override the frame folder |
| `--depth-dir` | `ENDO_DEPTH_DIR` | override the depth folder |
| `--out-dir` | `ENDO_OUT_DIR` | override a script's output directory |
| `--vis-dirs` | | optional OneSLAM `vis/` folders (unused by the scripts here) |

Defaults are relative to the checkout, so a checkout laid out with the input
trees alongside the scripts also works with no flags. Example:

```
python run_real8.py --data-root D:\data\Depth-Anything-V2 --work-dir .
python run_real9.py --data-root D:\data\Depth-Anything-V2 --work-dir .
python build_poses_pnp.py --work-dir .
python cli_paths.py --help
```

## Experiment variants

| Script | Variant in the report | Main change | Largest component |
|---|---|---|---|
| `run_real4.py` | R1 | 55 frames, `z = a/(r+b)` calibration | 50.0% |
| `run_real5.py` | R2 | 100 frames, interpolated poses, `z = a/r` | 74.4% |
| `run_real6.py` | R3 | R2 + windowed per-frame normalisation (W=7) | 33.7% |
| `run_real7.py` | R4 | R2 + per-frame normalisation (W=1) | 45.2% |
| `run_real9.py` | R6 | R2 + PnP poses only | 79.4% |
| `run_real8.py` | R5 (best) | PnP poses + tightened fusion and mask | 89.0% |

R5 is the recommended reproducible baseline: 100 frames, the single-parameter
disparity prior `z = a/r`, PnP-densified poses, truncation of 8 voxels,
surface weight threshold 0.6, and 24 px field-of-view erosion.

## Data availability

The endoscopic sequence and the preoperative CT are clinical data and are
**not distributed** with this repository. `data/`, `outputs/`,
`oneslam_2out/`, and all `out_real*/` reconstruction results are excluded by
`.gitignore`. Access to the underlying data is subject to ethics approval;
please contact the author. Third-party inputs are likewise not vendored:
Depth Anything V2 weights and per-frame `.npy` depth maps, OneSLAM outputs
(`keyframes.pickle`, `points.pickle`, `pose_point_map.pickle`,
`poses_pred.txt`), and the endoscope intrinsics must be obtained upstream.

## Registration with preoperative CT (planned)

**Not implemented here.** The accompanying report describes a landmark-free
roadmap: use the SLAM trajectory as a centreline correspondence, the airway
radius as a metric scale reference, then a bounded arc-length search with a
closed-form similarity transform and trimmed point-to-plane ICP. This
repository contains no CT data, no registration script, and no registration
results; the registration part is a roadmap, not a reported result.

## Third-party components

Depth Anything V2, OneSLAM, and Tectonic are not copied into this repository;
see their upstream projects for their respective licenses. The reconstruction
code here was written for this study and depends only on the packages in
`requirements.txt`.
