# Jetson AnyGrasp test (RealSense D435i)

Runs [AnyGrasp](https://github.com/graspnet/anygrasp_sdk) (`dev` branch, aarch64 build) on a
Jetson Orin NX (JetPack 6.2) with an Intel RealSense D435i, and checks that the grasp
coordinates are physically correct.

## Pipeline
```
RealSense -> colour + depth + intrinsics -> 3D point cloud -> AnyGrasp -> grasps.json -> checks
01_capture_rgbd.py                          02_run_anygrasp.py                03_verify_coords.py
```

## Files
| File | Job |
|---|---|
| `run_anygrasp.sh` | One command: capture, depth picture, AnyGrasp, coordinate check |
| `01_capture_rgbd.py` | Saves `color.png`, `depth.png` (mm) and `intrinsics.json` from the camera |
| `02_run_anygrasp.py` | Runs AnyGrasp on a captured scene (run from `anygrasp_sdk/grasp_detection`) |
| `grasp_io.py` | Shared: point cloud, workspace box, `grasps.json` + overlay image |
| `03_verify_coords.py` | Checks each grasp (reprojection, depth match, workspace, width, rotation); optional ruler (`--gt`) and robot-frame (`--T`) checks |
| `04_repeatability.sh` | Runs N times on a still scene, reports jitter of the best grasp |
| `measure.py` | Ruler check: 3D distance between image pixels |
| `00_check_env.sh` | Read-only environment check |
| `cam2base_example.json` | Placeholder camera-to-robot transform (hand-eye calibration) |
| `STEPS.md` | Full install steps |

## Run
```bash
bash ~/anygrasp_test/run_anygrasp.sh scene1
```
Coordinates are in metres in the camera frame (X right, Y down, Z out of the lens).
Use an opaque object 40-50 cm from the camera (the D435i can't see transparent objects or anything closer than ~28 cm).

Model weights, licences and captured scenes are not stored in this repo.
