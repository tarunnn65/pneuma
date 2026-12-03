#!/usr/bin/env bash
# Set up nnDetection on a fresh Runpod pod (step E1). Run it once per new pod:
#     bash /workspace/pneuma/training/setup_pod.sh
#
# The pod runs nnDetection's own base image, nvcr.io/nvidia/pytorch:21.11-py3 (Python 3.8, PyTorch 1.11,
# CUDA 11.5 with nvcc), so this repeats the steps of nnDetection's Dockerfile on top of it rather than
# building an image. Anything that must survive the pod lives on the network volume under /workspace;
# the pip packages go into the image's Python, which is wiped with the pod, so each new pod reinstalls them.
# Running it twice on the same pod is harmless: apt and pip skip what's there, and the clone is reused.
set -euo pipefail

# An SSH session doesn't get the container's environment: the image's PATH (Python is in /opt/conda/bin),
# CUDA_HOME and the pod's own variables are only given to the container's main process. So take them from it.
while IFS= read -r -d '' var; do export "$var"; done < /proc/1/environ
# The image's pip.conf also lists NVIDIA's old package mirror, pypi.ngc.nvidia.com, which no longer resolves:
# pip retried it 5 times for every package before using PyPI. Everything comes from PyPI anyway, so pip skips
# its config files entirely (an empty PIP_EXTRA_INDEX_URL doesn't work: pip falls back to the file's value).
export PIP_CONFIG_FILE=/dev/null

NNDET_COMMIT=97a58f3110b71caf1b4bcc1851e67cf11e987fc5   # main, Oct 2025; pinned so every pod builds the same code
SRC=/workspace/src/nnDetection

# nnDetection reads these; the pod sets them too, but setting them here means a plain shell works as well.
export det_data=${det_data:-/workspace/nndet/data}
export det_models=${det_models:-/workspace/nndet/models}
export OMP_NUM_THREADS=1                          # nnDetection's README: "Needs to be set!" (batchgenerators)
export det_num_threads=${det_num_threads:-6}      # augmentation workers; the A5000 pod has 9 vCPUs
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6}   # A5000, A40, A6000, 3090 are all Ampere sm_86
mkdir -p "$det_data" "$det_models" /workspace/src

echo "== 1. system packages (same list as nnDetection's Dockerfile)"
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake make wget gnupg build-essential \
    software-properties-common gdb ninja-build > /dev/null

echo "== 2. nnDetection source at $NNDET_COMMIT"
if [ ! -d "$SRC/.git" ]; then
    git clone -q https://github.com/MIC-DKFZ/nnDetection.git "$SRC"
fi
git -C "$SRC" fetch -q origin "$NNDET_COMMIT"
git -C "$SRC" checkout -q "$NNDET_COMMIT"

echo "== 3. Python packages (same pip steps as the Dockerfile)"
pip install -q numpy
pip install -q --upgrade requests urllib3
# requirements.txt leaves mlflow unpinned, so today's pip picks mlflow 2.x, whose databricks-sdk needs
# protobuf >= 4.25; the image's TensorBoard 2.7 (2021) only works with protobuf <= 3.20, and nndet_train
# then crashes on import. Pinning both to nnDetection's own era, in the same resolve, keeps them consistent.
pip install -q -r "$SRC/requirements.txt" "mlflow<2" "protobuf<3.21"
pip install -q hydra-core --upgrade --pre
pip install -q git+https://github.com/mibaumgartner/pytorch_model_summary.git

echo "== 4. compile nnDetection's CUDA ops and install it (a few minutes)"
# The README: delete build/ before reinstalling, or it won't recompile. A new pod may have a different
# Python, so I always rebuild rather than trust a build left on the volume by an earlier pod.
rm -rf "$SRC/build"
(cd "$SRC" && FORCE_CUDA=1 pip install -q -v -e . > /workspace/src/nndet_build.log 2>&1) \
    || { echo "build failed; see /workspace/src/nndet_build.log"; exit 1; }

echo "== 5. versions and nnDetection's own install test"
cd /tmp   # the README: not from inside a source folder, or Python imports the wrong copy
python - <<'EOF'
import platform, torch
print(f"python {platform.python_version()}, torch {torch.__version__}, CUDA {torch.version.cuda}, "
      f"cuDNN {torch.backends.cudnn.version()}")
assert torch.cuda.is_available(), "torch can't see a GPU"
print(f"GPU: {torch.cuda.get_device_name(0)}, compute capability {torch.cuda.get_device_capability(0)}")
EOF
python -c "import torch; import nndet._C; import nndet" && echo "nnDetection import test: PASSED"
echo "nnDetection commit: $(git -C "$SRC" rev-parse HEAD)"
