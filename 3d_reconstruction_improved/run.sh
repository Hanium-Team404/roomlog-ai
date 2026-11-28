#!/bin/bash
# raw 스캔 폴더에서 LaMa 인페인팅까지 적용한 usdz를 만든다. GPU 필요.
# 사용: bash run.sh <scan_dir> <scene> [frame_stride]
#   scan_dir: rgb.mp4, depth/, confidence/, odometry.csv, camera_matrix.csv, keyframes/ 가 있는 폴더
#   출력: results/<scene>/05_usdz/<scene>.usdz
# conda 환경(usdz, lama)과 texrecon은 없을 때만 만든다.
set -euo pipefail
cd "$(dirname "$0")"

SCAN="${1:?사용법: bash run.sh <scan_dir> <scene> [frame_stride]}"
SCENE="${2:?사용법: bash run.sh <scan_dir> <scene> [frame_stride]}"
STRIDE="${3:-3}"
USDZ_ENV="${USDZ_ENV:-usdz}"
LAMA_ENV="${LAMA_ENV:-lama}"

# conda 내부 함수가 미정의 변수를 건드리므로 activate 동안만 -u를 끈다.
source "$(conda info --base)/etc/profile.d/conda.sh"
use_env() { set +u; conda activate "$1"; set -u; }
have_env() { conda env list | awk '{print $1}' | grep -qx "$1"; }
step() { echo ""; echo "======== $* ========"; }

command -v nvidia-smi >/dev/null 2>&1 || { echo "GPU 없음. 045 인페인팅은 GPU가 필요하다"; exit 1; }

step "환경 준비"
if ! have_env "$USDZ_ENV"; then
    conda create -n "$USDZ_ENV" -c conda-forge python=3.10 -y
    use_env "$USDZ_ENV"
    pip install open3d==0.19.0 opencv-python-headless numpy scipy pillow trimesh usd-core
fi
if ! have_env "$LAMA_ENV"; then
    conda create -n "$LAMA_ENV" -c conda-forge python=3.10 -y
    use_env "$LAMA_ENV"
    pip install torch==2.2.2 torchvision==0.17.2
    pip install simple-lama-inpainting open3d==0.19.0 opencv-python-headless "numpy<2" scipy pillow trimesh
fi
use_env "$USDZ_ENV"
[ -x texrecon-bin ] || bash build_texrecon.sh

step "1. 전처리 (동기화, depth 필터, loop closure, 프레임 선택)"
python 01_preprocess.py "$SCAN" --scene "$SCENE" --frame-stride "$STRIDE"

step "2. TSDF 메시"
python 02_tsdf_mesh.py "$SCAN" --scene "$SCENE"

step "3. texrecon 씬 구성 + 정합 검증"
python 03_make_scene.py "$SCAN" --scene "$SCENE"

step "4. 텍스처링"
bash 04_texture.sh "$SCENE"

step "4.5. 미관측 면 LaMa 인페인팅 (GPU)"
use_env "$LAMA_ENV"
python 045_inpaint_unseen.py "$SCENE"

step "5. usdz 패키징"
use_env "$USDZ_ENV"
python 05_make_usdz.py "$SCENE"

ls -lh "results/$SCENE/05_usdz/"
