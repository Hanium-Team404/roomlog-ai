#!/bin/bash
# [4단계] texrecon 텍스처링.
# 사용: bash 04_texture.sh <scene> [--tag <변형이름>] [추가 texrecon 옵션...]
#
# 옵션 설명 (유효값은 mvs-texturing libs/tex/settings.h 확인):
#   --outlier_removal=gauss_damping   색 아웃라이어 관측의 가중치를 낮춘다. clamping은 아예 버리기
#                                     때문에 관측이 전부 기각된 면이 검게 남는다.
#                                     유효값: none, gauss_damping, gauss_clamping
#   --keep_unseen_faces               카메라가 못 본 면도 유지 (구멍 방지, 해당 면은 색 없음)
#   global/local seam leveling은 texrecon 기본 활성 (프레임 간 노출차 보정 + 이음매 블렌딩)
set -euo pipefail
cd "$(dirname "$0")"

SCENE="${1:?사용법: bash 04_texture.sh <scene> [--tag <변형이름>] [--poses colormap] [--out-tag <이름>]}"
shift

TAG=""        # 메시 변형 (02_tsdf_mesh_<tag>)
POSES=""      # pose 변형 (03_scene_colormap)
OUT_TAG=""    # 출력 폴더 이름. 미지정 시 TAG를 따른다
EXTRA=()      # 나머지는 texrecon에 그대로 넘긴다
# 인식 못 한 인자에서 멈추지 않고 끝까지 훑는다. 중간에 멈추면 뒤에 온 --tag를 놓쳐서
# 엉뚱한 메시를 텍스처링하고도 에러가 안 난다.
while [ $# -gt 0 ]; do
    case "$1" in
        --tag) TAG="_${2:?--tag 에 값이 필요하다}"; shift 2 ;;
        --out-tag) OUT_TAG="_${2:?--out-tag 에 값이 필요하다}"; shift 2 ;;
        --poses) POSES="${2:?--poses 에 값이 필요하다}"; shift 2 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done
[ -n "$OUT_TAG" ] || OUT_TAG="$TAG"

if [ "$POSES" = "colormap" ]; then
    SCENE_DIR="results/$SCENE/03_scene_colormap"
else
    SCENE_DIR="results/$SCENE/03_scene"
fi
MESH="results/$SCENE/02_tsdf_mesh${TAG}/mesh_tex.ply"
OUT_DIR="results/$SCENE/04_textured${OUT_TAG}"

VALIDATION="$SCENE_DIR/validation${TAG}.json"
[ -f "$VALIDATION" ] || { echo "[texture] $VALIDATION 없음. 03_make_scene --tsdf-tag 먼저"; exit 1; }
python - "$VALIDATION" <<'EOF'
import json, sys
report = json.load(open(sys.argv[1]))
assert report["passed"], "03 검증 실패 상태. 04 진행 금지"
EOF
[ -f "$MESH" ] || { echo "[texture] $MESH 없음"; exit 1; }
[ -x ./texrecon-bin ] || { echo "[texture] texrecon-bin 없음. build_texrecon.sh 먼저"; exit 1; }

mkdir -p "$OUT_DIR"
echo "[texture] texrecon 시작: $MESH -> $OUT_DIR"
# 로그를 남긴다. "N faces have not been seen"을 06_compare가 커버리지 지표로 읽는다.
# --keep_unseen_faces를 쓰지 않는다. 켜면 texrecon 내장 hole filling(정점 100개 이하의 작은 구멍만)이
# 못 채운 미관측 면을 색 없는 공용 3x3 텍스처에 묶어 검게 내보낸다 (mvs-texturing issue #152).
# 대신 그 면들을 obj에서 빠지게 두고, 05_make_usdz가 mesh_tex.ply의 TSDF 정점 색으로 구워 채운다.
./texrecon-bin "$SCENE_DIR" "$MESH" "$OUT_DIR/textured" \
    --outlier_removal=gauss_damping \
    ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$OUT_DIR/texrecon.log"

[ -f "$OUT_DIR/textured.obj" ] || { echo "[texture] 실패: textured.obj 미생성"; exit 1; }
echo "[texture] 완료: $OUT_DIR/textured.obj"
ls -lh "$OUT_DIR"
