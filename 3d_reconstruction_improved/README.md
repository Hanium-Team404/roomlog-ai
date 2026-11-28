# 3D Reconstruction 개선판 (기록용)

배포 중인 R01 파이프라인(`app/services/reconstruction/`)을 기준으로, 연구 서버에서 추가로 개선한 최종 버전을 남긴 폴더다.
서버 코드에는 연결되어 있지 않으며 `app/`은 이 폴더를 참조하지 않는다. 단독으로 실행하는 스크립트 모음이다.

## 배포 코드 대비 달라진 점

| 항목 | 배포 코드 (`app/services/reconstruction`) | 이 폴더 |
|---|---|---|
| 미관측 면 처리 | TSDF 정점 색을 텍스처로 구워 채움 | 정점 색으로 채운 뒤, LaMa 인페인팅으로 주변 질감을 이어 붙임 (`045_inpaint_unseen.py`) |
| 텍스처 소스 프레임 | 9프레임당 1장 | 3프레임당 1장 |
| 텍스처링용 메시 | 15만 삼각형 | 30만 삼각형 |
| 실행 환경 | CPU, 컨테이너 메모리 3GB | GPU 필요 (LaMa 추론과 뷰별 렌더링) |

전처리(프레임 offset 추정, depth 경계 필터, ICP loop closure), TSDF 융합, texrecon 텍스처링, 정합 검증, usdz 패키징은 배포 코드와 같은 로직이다. 배포 코드는 이 스크립트들(01~05)을 서비스 구조로 옮긴 것이다.

실질적인 개선은 미관측 면 인페인팅 하나다. 프레임 간격과 삼각형 수는 배포 시 메모리를 줄이려고 낮춘 값이고, 측정상 차이가 작았다(간격 3과 9의 미관측 면 비율 차이 0.5%p, 30만과 15만은 육안 차이 없음, `app/core/config.py` 주석 참고).

## 미관측 면 인페인팅 (045)

문제: texrecon은 어느 사진에도 잡히지 않은 면에 텍스처를 주지 못한다. 테스트 스캔(home5)에서 30만 면 중 68,720면(22.9%)이 해당했다. 배포 코드는 이 면을 TSDF 정점 색으로 채우는데, 사진 텍스처보다 흐릿하게 남는다.

방법: 렌더링, 인페인팅, 역투영을 반복한다.
1. 미관측 면을 모서리를 공유하는 것끼리 묶고, 큰 묶음은 공간 격자로 나눈다.
2. 묶음마다 촬영 궤적 위의 위치와 방 안 격자 위치를 후보로 두고, 그 묶음이 가장 많이 보이면서 채울 영역 비율이 20% 이하인 시점을 하나 고른다.
3. 그 시점에서 텍스처 메시를 렌더링하고, 비어 있는 자리를 마스크로 만들어 LaMa(big-lama)로 채운다.
4. 결과를 그 시점에서 보이는 미관측 면의 텍셀로 역투영한다. 가려진 텍셀은 깊이 검사로 걸러내고, 초기 패스에서는 깊이 불연속 경계 띠도 제외한다.
5. 채워지지 않은 면은 다시 묶어 다음 패스에서 다른 시점으로 처리한다(최대 8패스, 증가분 0.5%p 미만이면 종료). 끝까지 못 채운 텍셀은 정점 색이 남는다.

구조는 Text2Room(ICCV 2023), GenRC(ECCV 2024), PointDreamer의 방식을 참고했다. 묶음마다 시점을 하나만 쓰는 것은 시점별 독립 인페인팅이 만드는 이음새를 줄이기 위해서다. 인페인터는 `simple-lama-inpainting`(Apache 2.0)을 쓴다.

결과 (home5, 2026-10-12 실행, `docs/inpaint_meta_home5.json`)
- 미관측 면 텍셀의 44.2%가 인페인팅 결과로 대체됨. 나머지는 정점 색 유지.
- usdz 크기 92MB(정점 색만) → 93MB(인페인팅 포함).
- 시각적 개선 정도는 정량 평가하지 않았고 육안 비교만 했다.

비교 이미지. 한 장에 왼쪽부터 [미관측 면 그대로(검정) | 정점 색 채움(배포 방식) | LaMa 인페인팅] 순서다.

![천장 모서리](docs/compare_ceiling.png)

## 배포에 넣지 않은 이유

045 단계는 LaMa 추론과 시점마다 반복되는 렌더링을 실용적인 시간 안에 처리하려면 GPU가 필요하다. GPU 서버 대여 비용이 커서 배포 코드에는 반영하지 않았다.

## 시도했지만 채택하지 않은 것 (코드 미포함)

- depth 초해상(Prompt Depth Anything, Prior Depth Anything): LiDAR depth를 RGB 해상도급으로 올려 TSDF에 넣었으나 평면 오차와 미관측 면 비율이 원본 depth보다 나빴다.
- color map optimization으로 pose 미세보정: 최종 결과에는 loop closure로 보정한 pose를 그대로 썼다.

`02_tsdf_mesh.py`의 `--depth-source sr`, `03_make_scene.py`와 `04_texture.sh`의 `--poses colormap` 옵션은 위 실험용이며, 해당 단계 스크립트가 이 폴더에 없어 쓰지 않는다.

## 파일

| 파일 | 역할 |
|---|---|
| `01_preprocess.py` | RGB와 odometry 프레임 offset 추정, depth 필터, loop closure pose 보정, 텍스처 소스 프레임 선택 |
| `02_tsdf_mesh.py` | TSDF 융합, 메시 추출, 파편 제거, 텍스처링용 단순화 |
| `03_make_scene.py` | texrecon 입력 씬 구성, 메시 투영 깊이와 LiDAR 깊이 정합 검증 |
| `04_texture.sh` | texrecon 텍스처링 |
| `045_inpaint_unseen.py` | 미관측 면 LaMa 인페인팅 (GPU) |
| `05_make_usdz.py` | usdz 패키징. 045 결과가 있으면 그것을, 없으면 정점 색을 굽는다 |
| `texlib.py` | 04, 045, 05가 같이 쓰는 미관측 면 판정과 텍스처 아틀라스 함수 |
| `build_texrecon.sh` | mvs-texturing 빌드 (conda, sudo 불필요) |
| `run.sh` | 01부터 05까지 순서대로 실행 |

## 실행

```bash
bash run.sh <scan_dir> <scene> [frame_stride]
# 예: bash run.sh ../data/scan_keyframe_0831 home5
# 출력: results/<scene>/05_usdz/<scene>.usdz
```

`scan_dir`는 iOS 앱이 만든 스캔 폴더(rgb.mp4, depth, confidence, odometry.csv, camera_matrix.csv, keyframes)다. conda 환경 `usdz`, `lama`와 texrecon은 없을 때만 만든다. 개별 스크립트는 연구 폴더에서 검증한 것을 그대로 옮겼고, `run.sh`는 이 폴더용으로 새로 묶은 것이라 전체 실행은 아직 돌려 보지 않았다.
