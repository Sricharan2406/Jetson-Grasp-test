# AnyGrasp on Jetson Orin NX (JetPack 6.2 / L4T R36.5) + RealSense D435i

Safety: nothing here upgrades JetPack, touches NVIDIA drivers/CUDA, changes ROS, patches the kernel or uses `sudo pip`.
All Python packages live in `~/anygrasp_env`.

Every new terminal starts with:
```bash
unset PYTHONPATH
source ~/anygrasp_env/bin/activate
```

## 1. Base tools, environment, camera, PyTorch
```bash
sudo apt install -y git file python3-venv python3-dev build-essential cmake ninja-build libopenblas-dev libusb-1.0-0-dev
python3 -m venv ~/anygrasp_env && source ~/anygrasp_env/bin/activate
pip install --upgrade pip wheel "setuptools<70"
pip install "numpy<2" scipy pillow tqdm open3d transforms3d trimesh opencv-python Cython pyrealsense2 ninja
sudo cp 99-realsense-libusb.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
```

## 2. AnyGrasp SDK + licence + weights
```bash
git clone -b dev https://github.com/graspnet/anygrasp_sdk.git ~/anygrasp_sdk
cd ~/anygrasp_sdk/grasp_detection
cp gsnet_versions/aarch64/gsnet.cpython-310-aarch64-linux-gnu.so gsnet.so
# licence folder -> grasp_detection/license/ ; checkpoint_detection.tar -> grasp_detection/log/
python3 -c "from gsnet import check_license; check_license('license')"
```

## 3. graspnetAPI
```bash
pip install ipython matplotlib scikit-learn scikit-image autolab_core cvxopt grasp_nms "numpy<2"
git clone https://github.com/graspnet/graspnetAPI.git ~/anygrasp_deps/graspnetAPI
cd ~/anygrasp_deps/graspnetAPI && pip install --no-deps .
```

## 4. Build MinkowskiEngine and AnyGrasp's pointnet2
```bash
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST="8.7" MAX_JOBS=2
cd ~/anygrasp_deps && git clone -b cuda-12-1 https://github.com/chenxi-wang/MinkowskiEngine.git
cd MinkowskiEngine && python setup.py install --blas=openblas --blas_include_dirs=/usr/include/aarch64-linux-gnu/openblas-pthread --force_cuda
cd ~/anygrasp_sdk/pointnet2 && python setup.py install
```

## 5. Test
```bash
cd ~/anygrasp_sdk/grasp_detection && python3 demo.py --checkpoint_path log/checkpoint_detection.tar
bash ~/anygrasp_test/run_anygrasp.sh scene1
```
