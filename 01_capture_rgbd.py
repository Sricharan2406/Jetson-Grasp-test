#!/usr/bin/env python3
"""Run ON THE JETSON. Capture an aligned colour + depth frame and the camera intrinsics.

Saves into --out:  color.png, depth.png (uint16, millimetres), intrinsics.json
Usage:  python3 01_capture_rgbd.py --cam realsense --out scene1
        python3 01_capture_rgbd.py --cam orbbec    --out scene1
        python3 01_capture_rgbd.py --cam zed       --out scene1
"""
import argparse, json, os, time
import numpy as np
from PIL import Image


def capture_realsense(w, h):
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, 30)
    cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, 30)
    prof = pipe.start(cfg)
    depth_scale = prof.get_device().first_depth_sensor().get_depth_scale()  # m per unit
    align = rs.align(rs.stream.color)
    try:
        for _ in range(30):  # let auto-exposure settle
            pipe.wait_for_frames()
        fr = align.process(pipe.wait_for_frames())
        c, d = fr.get_color_frame(), fr.get_depth_frame()
        intr = c.profile.as_video_stream_profile().intrinsics
        color = np.asanyarray(c.get_data()).copy()
        depth_m = np.asanyarray(d.get_data()).astype(np.float32) * depth_scale
    finally:
        pipe.stop()
    K = dict(fx=intr.fx, fy=intr.fy, cx=intr.ppx, cy=intr.ppy, width=intr.width, height=intr.height)
    return color, depth_m, K


def capture_orbbec():
    # pyorbbecsdk v2 (https://github.com/orbbec/pyorbbecsdk)
    from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat, AlignFilter, OBStreamType
    pipe, cfg = Pipeline(), Config()
    cprof = pipe.get_stream_profile_list(OBSensorType.COLOR_SENSOR).get_video_stream_profile(0, 0, OBFormat.RGB, 0)
    dprof = pipe.get_stream_profile_list(OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
    cfg.enable_stream(cprof); cfg.enable_stream(dprof)
    pipe.start(cfg)
    align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
    try:
        for _ in range(60):
            fs = pipe.wait_for_frames(1000)
            if fs is None:
                continue
            fs = align.process(fs)
            if fs is None:
                continue
            fs = fs.as_frame_set()
            c, d = fs.get_color_frame(), fs.get_depth_frame()
            if c is None or d is None:
                continue
        w, h = c.get_width(), c.get_height()
        color = np.frombuffer(c.get_data(), dtype=np.uint8).reshape(h, w, 3).copy()
        depth_m = np.frombuffer(d.get_data(), dtype=np.uint16).reshape(d.get_height(), d.get_width()).astype(np.float32) \
            * d.get_depth_scale() / 1000.0
        ci = pipe.get_camera_param().rgb_intrinsic
        K = dict(fx=ci.fx, fy=ci.fy, cx=ci.cx, cy=ci.cy, width=w, height=h)
    finally:
        pipe.stop()
    return color, depth_m, K


def capture_zed():
    # Stereolabs ZED (needs the ZED SDK + its Python API "pyzed")
    import pyzed.sl as sl
    cam = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD720
    init.coordinate_units = sl.UNIT.METER
    init.depth_mode = getattr(sl.DEPTH_MODE, "NEURAL", None) or sl.DEPTH_MODE.ULTRA
    init.depth_minimum_distance = 0.2
    err = cam.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"ZED open failed: {err}")
    rt = sl.RuntimeParameters()
    img, dep = sl.Mat(), sl.Mat()
    try:
        for _ in range(30):  # let exposure and depth settle
            cam.grab(rt)
        if cam.grab(rt) != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError("ZED grab failed")
        cam.retrieve_image(img, sl.VIEW.LEFT)
        cam.retrieve_measure(dep, sl.MEASURE.DEPTH)  # aligned to the left image, metres
        color = img.get_data()[:, :, :3][:, :, ::-1].copy()  # BGRA -> RGB
        depth_m = np.nan_to_num(dep.get_data().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        c = cam.get_camera_information().camera_configuration.calibration_parameters.left_cam
        K = dict(fx=c.fx, fy=c.fy, cx=c.cx, cy=c.cy, width=color.shape[1], height=color.shape[0])
    finally:
        cam.close()
    return color, depth_m, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", choices=["realsense", "orbbec", "zed"], default="realsense")
    ap.add_argument("--out", default="scene_" + time.strftime("%H%M%S"))
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    a = ap.parse_args()

    if a.cam == "realsense":
        color, depth_m, K = capture_realsense(a.w, a.h)
    elif a.cam == "zed":
        color, depth_m, K = capture_zed()
    else:
        color, depth_m, K = capture_orbbec()
    os.makedirs(a.out, exist_ok=True)
    Image.fromarray(color).save(f"{a.out}/color.png")
    Image.fromarray(np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)).save(f"{a.out}/depth.png")
    K["depth_scale"] = 1000.0  # depth.png units per metre
    json.dump(K, open(f"{a.out}/intrinsics.json", "w"), indent=2)

    valid = depth_m[depth_m > 0]
    print(f"Saved to {a.out}/  ({color.shape[1]}x{color.shape[0]})")
    print(f"Intrinsics: fx={K['fx']:.1f} fy={K['fy']:.1f} cx={K['cx']:.1f} cy={K['cy']:.1f}")
    print(f"Valid depth: {100*valid.size/depth_m.size:.0f}% of pixels, "
          f"range {valid.min():.3f}-{valid.max():.3f} m, median {np.median(valid):.3f} m" if valid.size else "NO VALID DEPTH")


if __name__ == "__main__":
    main()
