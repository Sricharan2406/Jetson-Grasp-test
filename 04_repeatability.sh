#!/usr/bin/env bash
# Captures + detects N times on a STATIC scene and reports how much the best grasp jitters. Good: < 5 mm.
# Usage (venv active):
#   bash ~/anygrasp_test/04_repeatability.sh graspnet 5 ~/graspnet-baseline/checkpoints/checkpoint-rs.tar
#   cd ~/anygrasp_sdk/grasp_detection && bash ~/anygrasp_test/04_repeatability.sh anygrasp 5 log/checkpoint_detection.tar
MODEL="${1:-graspnet}"; N="${2:-5}"; CKPT="${3}"
T="$HOME/anygrasp_test"
[ -z "$CKPT" ] && { echo "Give the checkpoint path as 3rd argument"; exit 1; }
for i in $(seq 1 "$N"); do
  python3 "$T/01_capture_rgbd.py" --out "$T/rep_$i" >/dev/null
  python3 "$T/02_run_${MODEL}.py" --scene "$T/rep_$i" --checkpoint_path "$CKPT" --top 1 >/dev/null 2>&1 \
    && echo "run $i done" || echo "run $i FAILED"
done
python3 - "$T" "$N" <<'EOF'
import json, sys, numpy as np
T, N = sys.argv[1], int(sys.argv[2])
P = []
for i in range(1, N+1):
    try: P.append(json.load(open(f"{T}/rep_{i}/grasps.json"))["grasps"][0]["translation"])
    except Exception: pass
P = np.array(P)
if len(P) < 2: sys.exit("Not enough successful runs")
std = P.std(axis=0) * 1000
print(f"{len(P)} runs. Best-grasp std: X={std[0]:.1f} Y={std[1]:.1f} Z={std[2]:.1f} mm")
print("RESULT:", "PASS (stable)" if std.max() < 5 else "UNSTABLE - similar grasps may be swapping rank; check the overlays")
EOF
