"""Shared helpers: load a captured scene, save grasps.json + overlay. Used by both runners
(02_run_graspnet.py and 02_run_anygrasp.py) so the coordinate tests work the same for both."""
import json
import numpy as np
from PIL import Image, ImageDraw


def load_scene(scene, zmax):
    K = json.load(open(f"{scene}/intrinsics.json"))
    colors = np.array(Image.open(f"{scene}/color.png").convert("RGB"), dtype=np.float32) / 255.0
    depths = np.array(Image.open(f"{scene}/depth.png")).astype(np.float32)
    fx, fy, cx, cy, scale = K["fx"], K["fy"], K["cx"], K["cy"], K["depth_scale"]
    xmap, ymap = np.meshgrid(np.arange(depths.shape[1]), np.arange(depths.shape[0]))
    z = depths / scale
    x = (xmap - cx) / fx * z
    y = (ymap - cy) / fy * z
    valid = (z > 0) & (z < zmax)
    points = np.stack([x, y, z], axis=-1)[valid].astype(np.float32)
    cols = colors[valid].astype(np.float32)
    return K, points, cols


def workspace_mask(points, lims):
    xmin, xmax, ymin, ymax, zmin, zmax = lims
    return ((points[:, 0] >= xmin) & (points[:, 0] <= xmax) &
            (points[:, 1] >= ymin) & (points[:, 1] <= ymax) &
            (points[:, 2] >= zmin) & (points[:, 2] <= zmax))


def save_results(gg, K, lims, scene, model_name):
    fx, fy, cx, cy = K["fx"], K["fy"], K["cx"], K["cy"]
    out = []
    print(f"\nModel: {model_name}")
    print(f"{'#':>2} {'score':>6} {'X(m)':>8} {'Y(m)':>8} {'Z(m)':>8} {'width(mm)':>9}  "
          f"{'tipX':>8} {'tipY':>8} {'tipZ':>8}  pixel(u,v)")
    for i, g in enumerate(gg):
        t = np.asarray(g.translation, dtype=float)
        R = np.asarray(g.rotation_matrix, dtype=float)
        tip = t + g.depth * R[:, 0]
        u, v = fx * t[0] / t[2] + cx, fy * t[1] / t[2] + cy
        out.append(dict(rank=i, score=float(g.score), translation=t.tolist(), tip=tip.tolist(),
                        rotation_matrix=R.tolist(), approach_axis=R[:, 0].tolist(),
                        width=float(g.width), height=float(g.height), depth=float(g.depth),
                        pixel=[float(u), float(v)]))
        print(f"{i:>2} {g.score:6.3f} {t[0]:8.4f} {t[1]:8.4f} {t[2]:8.4f} {g.width*1000:9.1f}  "
              f"{tip[0]:8.4f} {tip[1]:8.4f} {tip[2]:8.4f}  ({u:.0f},{v:.0f})")

    json.dump(dict(model=model_name, intrinsics=K, lims=lims, grasps=out),
              open(f"{scene}/grasps.json", "w"), indent=2)

    img = Image.open(f"{scene}/color.png").convert("RGB")
    dr = ImageDraw.Draw(img)
    for gd in reversed(out):
        u, v = gd["pixel"]
        R = np.array(gd["rotation_matrix"])
        half_px = gd["width"] / 2 * fx / gd["translation"][2]
        a = R[:, 1][:2]
        a = a / (np.linalg.norm(a) + 1e-9) * half_px
        c = (0, 255, 0) if gd["rank"] == 0 else (255, 200, 0)
        dr.line([u - a[0], v - a[1], u + a[0], v + a[1]], fill=c, width=3)
        dr.ellipse([u - 5, v - 5, u + 5, v + 5], outline=c, width=2)
        dr.text((u + 7, v - 7), str(gd["rank"]), fill=c)
    img.save(f"{scene}/grasps_overlay.png")
    print(f"\nSaved {scene}/grasps.json and grasps_overlay.png (green = best grasp)")
    print("X right, Y down, Z forward from the camera lens, in metres. 'tip' = where the gripper tip ends up.")


def show_3d(points, cols, gg):
    import open3d as o3d
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(cols)
    trans = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    cloud.transform(trans)
    grippers = gg.to_open3d_geometry_list()
    for gr in grippers:
        gr.transform(trans)
    o3d.visualization.draw_geometries([*grippers, cloud])
