#!/usr/bin/env bash
# One-command test: capture -> depth picture -> GraspNet -> coordinate check.
# Usage: bash ~/anygrasp_test/run_test.sh scene3
# Optional: LIMS="-0.15 0.15 -0.20 0.20 0.25 0.65" bash run_test.sh scene3
set -e
unset PYTHONPATH
source ~/anygrasp_env/bin/activate
S=~/anygrasp_test/${1:-scene}
LIMS=${LIMS:-"-0.15 0.15 -0.20 0.20 0.25 0.65"}
echo "=== 1. Capture ==="
python3 ~/anygrasp_test/01_capture_rgbd.py --out "$S"
echo "=== 2. Depth picture ==="
python3 - "$S" <<'PYEOF'
import sys, numpy as np
from PIL import Image
s = sys.argv[1]
d = np.array(Image.open(f"{s}/depth.png")).astype(float)
d[(d == 0) | (d > 1000)] = 1000
Image.fromarray((255 - d / 1000 * 255).astype(np.uint8)).save(f"{s}/depth_vis.png")
print("depth_vis.png saved")
PYEOF
echo "=== 3. Grasp detection ==="
python3 ~/anygrasp_test/02_run_graspnet.py --scene "$S" --checkpoint_path ~/graspnet-baseline/checkpoints/checkpoint-rs.tar --lims $LIMS 2>&1 | grep -vE "WARNING|UserWarning|torch.cross|linalg.cross|axis_z"
echo "=== 4. Coordinate check ==="
python3 ~/anygrasp_test/03_verify_coords.py --scene "$S"
echo "=== DONE: images in $S ==="
