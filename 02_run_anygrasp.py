#!/usr/bin/env python3
"""Real AnyGrasp (needs a valid licence for THIS machine). Run from ~/anygrasp_sdk/grasp_detection.
Writes grasps.json + grasps_overlay.png.

Usage (venv active):
  cd ~/anygrasp_sdk/grasp_detection
  python3 ~/anygrasp_test/02_run_anygrasp.py --scene ~/anygrasp_test/scene1 \
      --checkpoint_path log/checkpoint_detection.tar --vis
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.getcwd())
from grasp_io import load_scene, workspace_mask, save_results, show_3d  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--checkpoint_path", required=True)
    ap.add_argument("--max_gripper_width", type=float, default=0.1)
    ap.add_argument("--gripper_height", type=float, default=0.03)
    ap.add_argument("--top_down", action="store_true")
    ap.add_argument("--vis", action="store_true")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--lims", type=float, nargs=6, default=[-0.30, 0.30, -0.30, 0.30, 0.15, 1.0],
                    metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"))
    cfgs = ap.parse_args()
    cfgs.max_gripper_width = max(0.0, min(0.1, cfgs.max_gripper_width))

    from gsnet import create_detector
    K, points, cols = load_scene(cfgs.scene, cfgs.lims[5])
    ws = workspace_mask(points, cfgs.lims)
    print(f"Point cloud: {len(points)} points, {int(ws.sum())} inside workspace box")
    if ws.sum() < 1000:
        sys.exit("Too few points in the workspace box — move the object/camera or change --lims")

    detector = create_detector(cfgs)
    if detector is None:
        sys.exit("create_detector failed — licence invalid for this machine, or wrong checkpoint path")

    params = {"dense_grasp": False, "collision_detection": True, "region_steering": ws}
    if cfgs.top_down:
        params.update(approach_steering=[0, 0, 1], approach_thresh=np.pi / 6)
    gg = detector.get_grasp(points, params)
    if gg is None or len(gg) == 0:
        sys.exit("AnyGrasp found NO grasps. Put an object inside the workspace box and retry.")

    gg = gg.nms().sort_by_score()[: cfgs.top]
    save_results(gg, K, cfgs.lims, cfgs.scene, "anygrasp")
    if cfgs.vis:
        show_3d(points, cols, gg)


if __name__ == "__main__":
    main()
