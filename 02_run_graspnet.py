#!/usr/bin/env python3
"""Open-source stand-in for AnyGrasp (no licence needed): graspnet-baseline.
Same inputs and same grasps.json output as 02_run_anygrasp.py, so 03/04 tests work unchanged.

Usage (venv active):
  python3 ~/anygrasp_test/02_run_graspnet.py --scene ~/anygrasp_test/scene1 \
      --checkpoint_path ~/graspnet-baseline/checkpoints/checkpoint-rs.tar --vis
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from grasp_io import load_scene, workspace_mask, save_results, show_3d  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--checkpoint_path", required=True, help="checkpoint-rs.tar (trained on RealSense)")
    ap.add_argument("--gb_root", default=os.path.expanduser("~/graspnet-baseline"))
    ap.add_argument("--num_point", type=int, default=20000)
    ap.add_argument("--num_view", type=int, default=300)
    ap.add_argument("--collision_thresh", type=float, default=0.01, help="0 = off")
    ap.add_argument("--voxel_size", type=float, default=0.01)
    ap.add_argument("--max_gripper_width", type=float, default=0.1)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--vis", action="store_true")
    ap.add_argument("--lims", type=float, nargs=6, default=[-0.30, 0.30, -0.30, 0.30, 0.15, 1.0],
                    metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"))
    a = ap.parse_args()

    for sub in ("models", "dataset", "utils", "pointnet2", "knn", ""):
        sys.path.append(os.path.join(a.gb_root, sub))
    import torch
    from graspnetAPI import GraspGroup
    from graspnet import GraspNet, pred_decode
    from collision_detector import ModelFreeCollisionDetector

    K, points, cols = load_scene(a.scene, a.lims[5])
    m = workspace_mask(points, a.lims)
    pts, pcols = points[m], cols[m]
    print(f"Points inside workspace box: {len(pts)}")
    if len(pts) < 1000:
        sys.exit("Too few points in the workspace box — move the object/camera or change --lims")

    idx = np.random.choice(len(pts), a.num_point, replace=len(pts) < a.num_point)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    net = GraspNet(input_feature_dim=0, num_view=a.num_view, num_angle=12, num_depth=4,
                   cylinder_radius=0.05, hmin=-0.02, hmax_list=[0.01, 0.02, 0.03, 0.04], is_training=False)
    net.to(device)
    ckpt = torch.load(a.checkpoint_path, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    end_points = {"point_clouds": torch.from_numpy(pts[idx][np.newaxis]).to(device),
                  "cloud_colors": pcols[idx]}
    with torch.no_grad():
        end_points = net(end_points)
        preds = pred_decode(end_points)
    gg = GraspGroup(preds[0].detach().cpu().numpy())
    print(f"Raw grasps: {len(gg)}")

    if a.collision_thresh > 0:
        det = ModelFreeCollisionDetector(pts, voxel_size=a.voxel_size)
        coll = det.detect(gg, approach_dist=0.05, collision_thresh=a.collision_thresh)
        gg = gg[~coll]
        print(f"After collision check: {len(gg)}")
    gg = gg[gg.widths <= a.max_gripper_width]
    if len(gg) == 0:
        sys.exit("No grasps left. Put an object inside the workspace box and retry.")

    gg = gg.nms().sort_by_score()[: a.top]
    save_results(gg, K, a.lims, a.scene, "graspnet-baseline")
    if a.vis:
        show_3d(pts, pcols, gg)


if __name__ == "__main__":
    main()
