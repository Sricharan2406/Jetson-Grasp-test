#!/usr/bin/env bash
# One-command REAL AnyGrasp test: capture -> depth picture -> AnyGrasp -> coordinate check.
# Scenes are saved in ~/anygrasp_real/<scene>.
# Usage: bash ~/anygrasp_test/run_anygrasp.sh scene1
# Optional: LIMS="-0.15 0.15 -0.20 0.20 0.25 0.65" bash run_anygrasp.sh scene1
set -e
unset PYTHONPATH
source ~/anygrasp_env/bin/activate
S=~/anygrasp_real/${1:-scene}
LIMS=${LIMS:-"-0.15 0.15 -0.20 0.20 0.25 0.65"}
CAM=${CAM:-realsense}   # CAM=zed bash run_anygrasp.sh scene1
echo "=== 1. Capture ==="
python3 ~/anygrasp_test/01_capture_rgbd.py --cam "$CAM" --out "$S"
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
echo "=== 3. AnyGrasp ==="
cd ~/anygrasp_sdk/grasp_detection
python3 ~/anygrasp_test/02_run_anygrasp.py --scene "$S" --checkpoint_path log/checkpoint_detection.tar --lims $LIMS 2>&1 | grep -vE "WARNING|UserWarning"
echo "=== 4. Coordinate check ==="
python3 ~/anygrasp_test/03_verify_coords.py --scene "$S"
echo "=== DONE: images in $S ==="
