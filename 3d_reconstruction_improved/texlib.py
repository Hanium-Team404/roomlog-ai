"""05_make_usdz와 045_inpaint_unseen이 같이 쓰는 미관측 면 처리 공용 코드.

미관측 면: texrecon이 어느 사진에도 못 본 면. 04를 --keep_unseen_faces 없이 돌리면 textured.obj에서 빠진다.
그 면들은 면마다 cell x cell 텍셀 칸을 가진 별도 아틀라스를 받는다 (bake_vertex_colors).
045가 그 아틀라스를 LaMa 인페인팅 결과로 덮어쓰고, 05가 아틀라스를 usdz에 싣는다.
두 스크립트가 같은 면 순서와 같은 칸 배치를 써야 하므로 여기서만 정의한다."""

import numpy as np
import open3d as o3d
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

CELL = 8           # 미관측 면 1개가 차지하는 텍셀 칸 (CELL x CELL)
MATCH_TOL = 1e-4   # obj와 ply의 면 중심 매칭 허용 오차 (m). obj는 텍스트 float라 ply(double)와 미세하게 다름


def match_faces(mesh_tex: o3d.geometry.TriangleMesh, geoms: list) -> np.ndarray:
    """mesh_tex.ply 면 -> textured.obj 면 인덱스(여러 서브메시를 이어붙인 순서). 없으면 -1.
    texrecon이 정점을 패치별로 복제해 인덱스가 바뀌므로 인덱스가 아니라 면 중심 좌표로 맞춘다."""
    V = np.asarray(mesh_tex.vertices)
    F = np.asarray(mesh_tex.triangles)
    ply_c = V[F].mean(1)
    obj_c = np.concatenate([g.triangles_center for g in geoms if len(g.faces)])
    dist, j = cKDTree(obj_c).query(ply_c, distance_upper_bound=MATCH_TOL)
    j = j.astype(np.int64)
    j[~np.isfinite(dist)] = -1
    return j


def unseen_faces(mesh_tex: o3d.geometry.TriangleMesh, geoms: list) -> np.ndarray:
    """obj에 없는 면 인덱스 (오름차순). 05와 045가 같은 순서를 쓰는 근거."""
    return np.where(match_faces(mesh_tex, geoms) < 0)[0]


def face_components(F_sub: np.ndarray):
    """면 부분집합을 edge 공유로 묶는다. 반환: (라벨 배열, 라벨별 면 수)."""
    edges = {}
    rows, cols = [], []
    for fi, tri in enumerate(F_sub):
        for e in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e = (min(e), max(e))
            if e in edges:
                rows.append(edges[e])
                cols.append(fi)
            else:
                edges[e] = fi
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(F_sub), len(F_sub)))
    n, lab = connected_components(A, directed=False)
    return lab, np.bincount(lab, minlength=n)


def cell_weights(cell: int = CELL) -> np.ndarray:
    """칸 안 텍셀 중심마다 삼각형 세 정점에 대한 무게중심 가중치 (cell, cell, 3).
    삼각형은 칸의 왼쪽 아래 직각삼각형(A=(0,0), B=(1,0), C=(0,1))에 놓인다.
    빗변 밖 텍셀은 빗변 위로 사영해 bilinear 샘플이 칸 밖으로 새지 않게 한다."""
    g = (np.arange(cell) + 0.5) / cell
    u, v = np.meshgrid(g, g)
    wB, wC = u.copy(), v.copy()
    s = wB + wC
    over = s > 1
    wB[over] /= s[over]
    wC[over] /= s[over]
    return np.stack([1 - wB - wC, wB, wC], -1)


def atlas_layout(n: int, cell: int = CELL):
    """n개 면을 정사각형에 가깝게 배치. 반환: (cols, rows, 면별 행 r, 면별 열 c)."""
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    idx = np.arange(n)
    return cols, rows, idx // cols, idx % cols


def atlas_uv(n: int, cell: int = CELL) -> np.ndarray:
    """면별 세 꼭짓점의 UV (3n, 2), USD st 규약(좌하단 원점). 꼭짓점을 반 텍셀 안쪽으로 넣는다."""
    cols, rows, r, c = atlas_layout(n, cell)
    Wpx, Hpx = cols * cell, rows * cell
    x0, y0 = c * cell + 0.5, r * cell + 0.5
    x1, y1 = (c + 1) * cell - 0.5, (r + 1) * cell - 0.5
    corners = np.stack([np.stack([x0, y0], 1), np.stack([x1, y0], 1), np.stack([x0, y1], 1)], 1)
    uv = corners.reshape(-1, 2).astype(np.float32)
    uv[:, 0] /= Wpx
    uv[:, 1] = 1.0 - uv[:, 1] / Hpx
    return uv


def blocks_to_atlas(block: np.ndarray, cell: int = CELL) -> np.ndarray:
    """(n, cell, cell, 3) float 0~1 -> 아틀라스 uint8 (rows*cell, cols*cell, 3)."""
    n = len(block)
    cols, rows, r, c = atlas_layout(n, cell)
    img = np.zeros((rows * cell, cols * cell, 3), np.float32)
    img.reshape(rows, cell, cols, cell, 3)[r, :, c, :, :] = block
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def bake_vertex_colors(V: np.ndarray, C: np.ndarray, F: np.ndarray, cell: int = CELL):
    """면마다 칸을 주고 세 정점 색을 무게중심 보간으로 채운다.
    반환: (아틀라스 uint8, faceVarying UV (3n, 2))"""
    block = np.einsum("hwk,nkc->nhwc", cell_weights(cell), C[F])
    return blocks_to_atlas(block, cell), atlas_uv(len(F), cell)


def texel_points(V: np.ndarray, F: np.ndarray, cell: int = CELL) -> np.ndarray:
    """칸 텍셀마다 대응하는 3D 점 (n, cell, cell, 3). 045가 인페인팅 뷰로 역투영할 때 쓴다."""
    return np.einsum("hwk,nkc->nhwc", cell_weights(cell), V[F])
