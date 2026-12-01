"""Ruler check: 3D position of image pixels and distances between them.
Usage: python3 measure.py <scene_dir> u1 v1 u2 v2 [u3 v3 ...]
"""
import sys, json, numpy as np
from PIL import Image
s = sys.argv[1]; uv = list(map(float, sys.argv[2:]))
K = json.load(open(f"{s}/intrinsics.json")); D = np.array(Image.open(f"{s}/depth.png")).astype(float) / K["depth_scale"]
def p3(u, v):
    u, v = int(u), int(v); w = D[max(0,v-4):v+5, max(0,u-4):u+5]; w = w[w > 0]
    z = float(np.median(w)); return np.array([(u-K["cx"])/K["fx"]*z, (v-K["cy"])/K["fy"]*z, z])
P = [p3(uv[i], uv[i+1]) for i in range(0, len(uv), 2)]
for i, p in enumerate(P): print(f"point {i+1}: X={p[0]*100:6.1f} Y={p[1]*100:6.1f} Z={p[2]*100:6.1f} cm")
for i in range(len(P)-1): print(f"distance {i+1}->{i+2}: {np.linalg.norm(P[i+1]-P[i])*100:.1f} cm")
