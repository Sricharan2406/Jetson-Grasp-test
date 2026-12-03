# Jetson grasp-detection test (RealSense D435i + GraspNet / AnyGrasp)

Tests a depth camera with a grasp-detection model on a Jetson Orin NX (JetPack 6.2),
and checks that the grasp coordinates are physically correct.

- **Now:** open-source [graspnet-baseline](https://github.com/graspnet/graspnet-baseline) (no licence).
- **Later:** [AnyGrasp](https://github.com/graspnet/anygrasp_sdk) (`dev` branch, aarch64 build) once a licence for this Jetson arrives.

Both runners write the same `grasps.json`, so the checks are identical for both.

## Pipeline
```
RealSense -> colour + depth + intrinsics -> 3D point cloud -> GraspNet/AnyGrasp -> grasps.json -> checks
01_capture_rgbd.py                          02_run_*.py                                         03_verify_coords.py
```

## Files
| File | Job |
|---|---|
| `run_test.sh` | One command: capture, depth picture, GraspNet, coordinate check |
| `run_anygrasp.sh` | Same, with real AnyGrasp (own env `~/anygrasp_real/env`, scenes in `~/anygrasp_real/`) |
| `01_capture_rgbd.py` | Saves `color.png`, `depth.png` (mm) and `intrinsics.json` from the camera |
| `02_run_graspnet.py` | Runs graspnet-baseline on a captured scene |
| `02_run_anygrasp.py` | Runs AnyGrasp on a captured scene (needs licence) |
| `grasp_io.py` | Shared: point cloud, workspace box, `grasps.json` + overlay image |
| `03_verify_coords.py` | Checks each grasp (reprojection, depth match, workspace, width, rotation); optional ruler (`--gt`) and robot-frame (`--T`) checks |
| `04_repeatability.sh` | Runs N times on a still scene, reports jitter of the best grasp |
| `measure.py` | Ruler check: 3D distance between image pixels |
| `00_check_env.sh` | Read-only environment check for AnyGrasp |
| `cam2base_example.json` | Placeholder camera-to-robot transform (hand-eye calibration) |
| `STEPS.md` | Full install steps |

## Run
```bash
bash ~/anygrasp_test/run_test.sh scene1
```
Coordinates are in metres in the camera frame (X right, Y down, Z out of the lens).
Use an opaque object 40-50 cm from the camera (the D435i can't see transparent objects or anything closer than ~28 cm).

Model weights, licences and captured scenes are not stored in this repo.
