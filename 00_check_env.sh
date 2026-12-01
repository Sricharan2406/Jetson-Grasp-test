#!/usr/bin/env bash
# Run ON THE JETSON (read-only — changes nothing). Activate the venv first:
#   source ~/anygrasp_env/bin/activate
# Usage: bash 00_check_env.sh ~/anygrasp_sdk
SDK="${1:-$HOME/anygrasp_sdk}"
GD="$SDK/grasp_detection"
ok(){ echo "  [OK]   $*"; }; bad(){ echo "  [FAIL] $*"; }; warn(){ echo "  [WARN] $*"; }

echo "== System =="
echo "  Arch: $(uname -m)   Python: $(python3 --version 2>&1)   venv: ${VIRTUAL_ENV:-NOT ACTIVE}"
[ -f /etc/nv_tegra_release ] && echo "  L4T: $(head -1 /etc/nv_tegra_release | cut -c1-60)"
[ -x /usr/local/cuda/bin/nvcc ] && ok "CUDA: $(/usr/local/cuda/bin/nvcc --version | tail -1)" || bad "nvcc not found at /usr/local/cuda/bin"

echo "== Python packages =="
python3 - <<'EOF'
import importlib
for m in ["numpy","scipy","PIL","open3d","torch","MinkowskiEngine","pointnet2","graspnetAPI","grasp_nms","pyrealsense2"]:
    try:
        mod = importlib.import_module(m)
        extra = ""
        if m == "torch":
            extra = f" {mod.__version__} cuda_available={mod.cuda.is_available()}"
        elif hasattr(mod, "__version__"):
            extra = f" {mod.__version__}"
        print(f"  [OK]   {m}{extra}")
    except Exception as e:
        print(f"  [MISS] {m}: {type(e).__name__}: {str(e)[:90]}")
EOF

echo "== AnyGrasp SDK ($GD) =="
if [ -d "$GD" ]; then
  if [ -f "$GD/gsnet.so" ]; then
    A=$(file -b "$GD/gsnet.so" | grep -oE 'x86-64|aarch64' | head -1)
    [ "$A" = "aarch64" ] && ok "gsnet.so is aarch64 (correct for Jetson)" || bad "gsnet.so is ${A:-unknown} — copy the aarch64 cpython-310 one"
  else
    bad "gsnet.so missing — cp gsnet_versions/aarch64/gsnet.cpython-310-aarch64-linux-gnu.so gsnet.so"
  fi
  [ -d "$GD/license" ] && ok "license/ folder present" || warn "license/ folder missing (needed to run; apply with your feature id)"
  ls "$GD"/log/*.tar >/dev/null 2>&1 && ok "checkpoint: $(ls "$GD"/log/*.tar | head -1)" || warn "no checkpoint in log/ (comes with the licence reply)"
  if [ -f "$GD/gsnet.so" ] && [ -d "$GD/license" ]; then
    echo "== Licence check =="
    ( cd "$GD" && python3 -c "from gsnet import check_license; check_license('license')" ) 2>&1 | tail -3
  fi
else
  bad "SDK not found at $GD"
fi

echo "== Camera =="
lsusb | grep -iE '8086:|realsense' && ok "RealSense on USB" || bad "No RealSense on USB"
python3 -c "import pyrealsense2 as rs; d=rs.context().query_devices(); print('  [OK]   pyrealsense2 sees', len(d), 'device(s):', [x.get_info(rs.camera_info.name)+' USB'+x.get_info(rs.camera_info.usb_type_descriptor) for x in d])" 2>&1 | tail -1
