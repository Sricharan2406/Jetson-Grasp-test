# Grasp detection on Jetson Orin (JetPack 6.2 / L4T R36.5) + RealSense D435i

Now: open-source GraspNet (no licence). Later: real AnyGrasp once the Jetson licence arrives.
Both write the same grasps.json, so the coordinate tests (03, 04) are identical for both.

## Safety
- Nothing here upgrades JetPack, touches NVIDIA drivers/CUDA, patches the kernel, changes ROS, or uses `sudo pip`.
- All Python packages go in `~/anygrasp_env`. Code goes in `~/graspnet-baseline`, `~/anygrasp_sdk`, `~/anygrasp_deps`, `~/anygrasp_test`.
- The only system changes are added apt tools (Part 0) and one camera permission file (Part 2).
- Undo everything:
  `rm -rf ~/anygrasp_env ~/graspnet-baseline ~/anygrasp_sdk ~/anygrasp_deps ~/anygrasp_test`
  `sudo rm /etc/udev/rules.d/99-realsense-libusb.rules`

Every new terminal for this work starts with:
```bash
unset PYTHONPATH
source ~/anygrasp_env/bin/activate
```

## Part 0: Base tools (done)
## Part 1: Python environment (done)

## Part 2: Camera
```bash
pip install pyrealsense2
sudo cp ~/99-realsense-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```
Unplug and replug the camera, then:
```bash
python3 ~/anygrasp_test/01_capture_rgbd.py --out ~/anygrasp_test/cam_test
```

## Part 3: PyTorch with GPU
```bash
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"     # 2.8.0 True
```

## Part G1: GraspNet code and Python packages
```bash
git clone https://github.com/graspnet/graspnet-baseline.git ~/graspnet-baseline
pip install transforms3d==0.4.2 trimesh pywavefront scikit-image h5py dill grasp_nms
python3 -c "import open3d; print('open3d', open3d.__version__)" || pip install open3d-unofficial-arm
mkdir -p ~/anygrasp_deps && cd ~/anygrasp_deps
git clone https://github.com/graspnet/graspnetAPI.git
cd graspnetAPI && pip install --no-deps .
```

## Part G2: Build the GraspNet GPU parts (about 10-20 min)
```bash
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST="8.7"
export MAX_JOBS=2
cd ~/graspnet-baseline/pointnet2 && python setup.py install
cd ~/graspnet-baseline/knn && python setup.py install
cd ~ && python3 -c "import torch, pointnet2._ext, knn_pytorch.knn_pytorch, graspnetAPI; print('GraspNet parts OK')"
```

## Part G3: Model weights
In the Jetson browser, open the graspnet-baseline README on GitHub, download `checkpoint-rs.tar` (Google Drive link, RealSense-trained), then:
```bash
mkdir -p ~/graspnet-baseline/checkpoints
mv ~/Downloads/checkpoint-rs.tar ~/graspnet-baseline/checkpoints/
```

## Part G4: Your camera + coordinate tests
Put one object 30-60 cm in front of the camera.
```bash
CK=~/graspnet-baseline/checkpoints/checkpoint-rs.tar
python3 ~/anygrasp_test/01_capture_rgbd.py --out ~/anygrasp_test/scene1
python3 ~/anygrasp_test/02_run_graspnet.py --scene ~/anygrasp_test/scene1 --checkpoint_path $CK --vis
python3 ~/anygrasp_test/03_verify_coords.py --scene ~/anygrasp_test/scene1
bash ~/anygrasp_test/04_repeatability.sh graspnet 5 $CK
xdg-open ~/anygrasp_test/scene1/grasps_overlay.png
```
Ruler check: measure, from the camera lens, the point where the best grasp (green) sits on the object,
in metres (X right, Y down, Z forward), then:
```bash
python3 ~/anygrasp_test/03_verify_coords.py --scene ~/anygrasp_test/scene1 --gt X Y Z
```
Pass: `[PASS]` on the top grasps, ruler error under 20 mm, repeatability under 5 mm, green line across the object.

## Later: switch to real AnyGrasp (once the Jetson licence arrives)
1. Build MinkowskiEngine (same exports as Part G2 first):
```bash
cd ~/anygrasp_deps
git clone -b cuda-12-1 https://github.com/chenxi-wang/MinkowskiEngine.git
cd MinkowskiEngine && python setup.py install --blas=openblas --force_cuda
cd ~/anygrasp_sdk/pointnet2 && python setup.py install
```
2. Put the new licence in `~/anygrasp_sdk/grasp_detection/license` and the checkpoint in `.../grasp_detection/log/`, then:
```bash
cd ~/anygrasp_sdk/grasp_detection
python3 -c "from gsnet import check_license; check_license('license')"
python3 ~/anygrasp_test/02_run_anygrasp.py --scene ~/anygrasp_test/scene1 --checkpoint_path log/checkpoint_detection.tar --vis
bash ~/anygrasp_test/04_repeatability.sh anygrasp 5 log/checkpoint_detection.tar
```
Same scene, same tests: compare the GraspNet and AnyGrasp results directly.
