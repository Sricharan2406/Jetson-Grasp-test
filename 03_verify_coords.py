#!/usr/bin/env python3
"""Run ON THE JETSON (no GPU needed). Checks whether AnyGrasp's coordinates are physically right.

Tests:
  1. Reprojection  - grasp centre projects inside the image and onto a real object (depth agrees).
  2. Workspace     - grasp lies inside the --lims box you gave AnyGrasp.
  3. Sanity        - width within gripper range, rotation matrix is a valid rotation.
  4. Ground truth  - (optional) compare best grasp with a point you measured with a ruler: --gt X Y Z
  5. Robot frame   - (optional) convert to robot base frame with a 4x4 camera->base matrix: --T cam2base.json

Usage:
  python3 03_verify_coords.py --scene scene1
  python3 03_verify_coords.py --scene scene1 --gt 0.02 0.05 0.45
  python3 03_verify_coords.py --scene scene1 --T cam2base.json
"""
import argparse, json
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--gt", type=float, nargs=3, metavar=("X", "Y", "Z"), help="measured object centre, camera frame, metres")
    ap.add_argument("--T", help="json file with 4x4 'T_cam2base' matrix")
    ap.add_argument("--depth_tol", type=float, default=0.03, help="metres")
    ap.add_argument("--gt_tol", type=float, default=0.02, help="metres")
    ap.add_argument("--max_width", type=float, default=0.10)
    a = ap.parse_args()

    data = json.load(open(f"{a.scene}/grasps.json"))
    K, lims, grasps = data["intrinsics"], data["lims"], data["grasps"]
    depth = np.array(Image.open(f"{a.scene}/depth.png")).astype(np.float32) / K["depth_scale"]
    H, W = depth.shape
    T = np.array(json.load(open(a.T))["T_cam2base"]) if a.T else None

    passed = 0
    for g in grasps:
        t = np.array(g["translation"]); R = np.array(g["rotation_matrix"])
        u, v = g["pixel"]; ui, vi = int(round(u)), int(round(v))
        fails = []

        # 1. reprojection + depth agreement (grasp centre sits roughly at/behind the visible surface)
        if not (0 <= ui < W and 0 <= vi < H):
            fails.append("projects outside image")
            surf = None
        else:
            patch = depth[max(0, vi-3):vi+4, max(0, ui-3):ui+4]
            patch = patch[patch > 0]
            surf = float(np.median(patch)) if patch.size else None
            if surf is None:
                fails.append("no depth at grasp pixel")
            elif not (-a.depth_tol <= t[2] - surf <= a.depth_tol + g["depth"]):
                fails.append(f"depth mismatch: grasp z={t[2]:.3f} surface={surf:.3f}")
        # 2. workspace
        if not (lims[0] <= t[0] <= lims[1] and lims[2] <= t[1] <= lims[3] and lims[4] <= t[2] <= lims[5]):
            fails.append("outside workspace lims")
        # 3. sanity
        if not (0 < g["width"] <= a.max_width + 1e-6):
            fails.append(f"width {g['width']*1000:.0f}mm out of range")
        if abs(np.linalg.det(R) - 1) > 1e-3 or np.abs(R.T @ R - np.eye(3)).max() > 1e-3:
            fails.append("invalid rotation matrix")

        status = "PASS" if not fails else "FAIL"
        passed += not fails
        s = f"{surf:.3f}" if surf is not None else "  -  "
        print(f"[{status}] #{g['rank']} score={g['score']:.3f} xyz=({t[0]:+.4f},{t[1]:+.4f},{t[2]:.4f}) m "
              f"surface_z={s} " + ("; ".join(fails)))
        if T is not None:
            pb = T @ np.append(t, 1.0); Rb = T[:3, :3] @ R
            tip = np.array(g.get("tip", t)); tb = T @ np.append(tip, 1.0)
            print(f"        robot base: centre=({pb[0]:+.4f},{pb[1]:+.4f},{pb[2]:+.4f}) m  "
                  f"tip=({tb[0]:+.4f},{tb[1]:+.4f},{tb[2]:+.4f}) m  approach axis={np.round(Rb[:,0],3).tolist()}")

    print(f"\n{passed}/{len(grasps)} grasps passed geometry checks")

    if a.gt:
        best = np.array(grasps[0]["translation"]); gt = np.array(a.gt)
        err = best - gt
        d = np.linalg.norm(err)
        print(f"\nGround truth check (best grasp vs your measurement):")
        print(f"  error X={err[0]*1000:+.1f} mm  Y={err[1]*1000:+.1f} mm  Z={err[2]*1000:+.1f} mm  |total|={d*1000:.1f} mm")
        print("  RESULT:", "PASS" if d <= a.gt_tol else f"FAIL (> {a.gt_tol*1000:.0f} mm) - check intrinsics/depth alignment or measurement")


if __name__ == "__main__":
    main()
