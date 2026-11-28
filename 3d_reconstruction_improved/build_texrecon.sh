#!/bin/bash
# mvs-texturing(texrecon) 빌드. sudo 없이 conda로 의존성 해결.
# 성공 시 ./texrecon-bin 심볼릭 링크 생성. 실패 시 즉시 중단 (우회 금지).
set -euo pipefail
cd "$(dirname "$0")"

echo "[build] conda 의존성 설치"
conda install -y -c conda-forge cmake make cxx-compiler c-compiler tbb-devel zlib libpng libjpeg-turbo libtiff

if [ ! -d mvs-texturing ]; then
    echo "[build] mvs-texturing 클론"
    git clone --recursive https://github.com/nmoehrle/mvs-texturing.git
fi

# mvs-texturing과 하위 의존성(mve 등)이 구버전 cmake_minimum_required를 선언해
# CMake 4.x에서 거부됨. 정책 하한을 3.5로 지정해 통과시킨다 (하위 빌드까지 적용되게 env로도).
export CMAKE_POLICY_VERSION_MINIMUM=3.5

cd mvs-texturing
rm -rf build && mkdir -p build && cd build
echo "[build] cmake 구성 (conda prefix: $CONDA_PREFIX)"
# -Wno-template-body: 내장 Eigen 3.3.2가 GCC 15의 엄격한 템플릿 검사에 걸리는 것 해제
cmake .. -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_CXX_FLAGS="-Wno-template-body" \
    -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
    -DCMAKE_INCLUDE_PATH="$CONDA_PREFIX/include" \
    -DCMAKE_LIBRARY_PATH="$CONDA_PREFIX/lib"
make -j"$(nproc)"

cd ../..
BIN=mvs-texturing/build/apps/texrecon/texrecon
[ -x "$BIN" ] || { echo "[build] 실패: $BIN 미생성"; exit 1; }
ln -sf "$BIN" texrecon-bin
# --help가 종료코드 1을 반환해도 정상. 로드 실패(라이브러리 등)만 걸러낸다.
set +e
./texrecon-bin --help > /dev/null 2>&1
code=$?
set -e
[ "$code" -le 1 ] || { echo "[build] 실패: texrecon 실행 오류 (exit $code)"; exit 1; }
echo "[build] 완료: ./texrecon-bin"
