"""[4.5단계] 미관측 면 인페인팅 (GPU). 04와 05 사이에 돈다.

texrecon이 못 본 면(obj에서 빠진 면)을 덩어리로 묶고, 덩어리마다 뷰 하나를 골라
  텍스처 메시를 그 뷰로 렌더 -> 미관측 자리를 마스크 -> LaMa로 채움 -> 미관측 면 텍셀에 역투영
한다. 어느 뷰에서도 못 채운 텍셀은 TSDF 정점 색(05의 기본 굽기)이 남는다.

구조의 출처:
  렌더, 인페인트, 역투영 순환: Text2Room (ICCV 2023), GenRC (ECCV 2024), PointDreamer.
  인페인터 LaMa: SPIn-NeRF (CVPR 2023), MVIP-NeRF가 Stable Diffusion과 정량 비교해 채택.
    NeRFiller는 큰 마스크 채우기에 LaMa가 특히 좋다고 보고. 물건을 지어내지 않고 배경 질감을 잇는다.
  뷰 선정: Text2Room complete_mesh()의 휴리스틱(후보 위치에서 미관측 픽셀 수 최대, 마스크 비율 상한
    max_inpaint_ratio=0.2, 최소 깊이 검사)을 따르되, 후보 위치는 격자 대신 촬영 궤적 위의 점을 쓴다
    (실제로 폰이 있었던 자리라 방 안 빈 공간이 보장됨).
  마스크 후처리: Text2Room inpaint()의 7x7 커널 dilate (dilate_iters=2).
  역투영 Non-Border-First: PointDreamer unproject.py. 깊이 불연속 경계 띠의 픽셀은 이 뷰에서 쓰지 않고
    다른 뷰에 양보한다. 끝까지 아무 뷰도 못 쓴 텍셀은 이웃 색(여기서는 정점 색)으로 남긴다.
  LaMa 호출: simple-lama-inpainting (big-lama JIT, Apache 2.0). 입력 RGB uint8 + 마스크(255=채움),
    내부에서 8의 배수로 symmetric 패딩하므로 출력을 원래 크기로 잘라 쓴다.

덩어리마다 뷰를 하나만 쓰는 이유: 뷰마다 따로 인페인팅하면 겹치는 자리에서 이음새가 생긴다
(arXiv 2311.12891, RoomPainter의 지적). 덩어리는 서로 겹치지 않으므로 한 덩어리 안에서는 충돌이 없다.

입력: results/<scene>/02_tsdf_mesh[_tag]/mesh_tex.ply, 04_textured[_tag]/textured.obj, 03_scene[_tag]/*.cam
출력: results/<scene>/045_inpaint[_tag]/tex_unseen.png (05가 읽음), faces.npy, meta.json, debug/
사용: python 045_inpaint_unseen.py <scene> [--tag T] [--tsdf-tag T] [--scene-tag T] [--dry-run]
"""

import argparse
import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image

from texlib import CELL, blocks_to_atlas, cell_weights, face_components, match_faces, texel_points

UP = np.array([0.0, 1.0, 0.0])  # ARKit world는 y-up 중력 정렬


def log(msg):
    print(f"[inpaint] {msg}", flush=True)


# ─────────────── 카메라 ───────────────

def look_at(pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """world->cam 회전 (행: x오른쪽, y아래, z앞. OpenCV 규약)."""
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, UP)
    if np.linalg.norm(x) < 1e-6:          # 바로 위나 아래를 볼 때
        x = np.cross(z, np.array([1.0, 0.0, 0.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def intrinsics(W: int, H: int, fov_deg: float):
    f = (W / 2) / np.tan(np.radians(fov_deg) / 2)
    return f, f, W / 2, H / 2


def load_cam_positions(scene_dir: Path) -> np.ndarray:
    """03의 MVE .cam에서 카메라 위치. 1행: tx ty tz r11..r33 (world->cam)."""
    pos = []
    for cam in sorted(glob.glob(str(scene_dir / "frame_*.cam"))):
        a = np.array(open(cam).read().splitlines()[0].split(), float)
        t, R = a[:3], a[3:].reshape(3, 3)
        pos.append(-R.T @ t)
    return np.array(pos)


# ─────────────── 렌더 (Open3D 광선 추적, GL 불필요) ───────────────

class Renderer:
    def __init__(self, mesh_tex, obj_uv, obj_img, obj_imgs, ply2obj, C):
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh_tex))
        self.V = np.asarray(mesh_tex.vertices)
        self.F = np.asarray(mesh_tex.triangles)
        self.C = C
        self.obj_uv, self.obj_img, self.obj_imgs, self.ply2obj = obj_uv, obj_img, obj_imgs, ply2obj

    def cast(self, pos, R, W, H, fov):
        fx, fy, cx, cy = intrinsics(W, H, fov)
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        d = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1).reshape(-1, 3) @ R
        rays = np.concatenate([np.broadcast_to(pos, d.shape), d], 1).astype(np.float32)
        out = self.scene.cast_rays(o3d.core.Tensor(rays))
        ids = out["primitive_ids"].numpy().reshape(H, W)
        bary = out["primitive_uvs"].numpy().reshape(H, W, 2)
        t = out["t_hit"].numpy().reshape(H, W)
        ids = np.where(ids == o3d.t.geometry.RaycastingScene.INVALID_ID, -1, ids.astype(np.int64))
        return ids, bary, t

    @staticmethod
    def texel_of(bary):
        """무게중심 (wB, wC) -> 칸 안 텍셀 (ty, tx). cell_weights의 배치(B는 +x, C는 +y)와 같은 규약."""
        tx = np.minimum((bary[..., 0] * CELL).astype(int), CELL - 1)
        ty = np.minimum((bary[..., 1] * CELL).astype(int), CELL - 1)
        return ty, tx

    def unfilled_mask(self, ids, bary, unseen_pos, filled):
        """미관측 면 중 아직 안 채운 텍셀에 떨어진 픽셀 + 배경(광선이 밖으로 나감)."""
        hit = ids >= 0
        slot = np.where(hit, unseen_pos[np.maximum(ids, 0)], -1)
        ty, tx = self.texel_of(bary)
        un = slot >= 0
        m = ~hit
        m[un] = ~filled[slot[un], ty[un], tx[un]]
        return m

    def shade(self, ids, bary, block, filled, unseen_pos):
        """픽셀 색: 본 면은 texrecon 아틀라스(최근접 텍셀), 미관측 면은 현재 아틀라스 텍셀
        (이전 패스가 채운 색이 있으면 그 색, 아니면 정점 색). 반환 (rgb uint8, 채워야 할 픽셀 mask)."""
        H, W = ids.shape
        rgb = np.zeros((H, W, 3), np.uint8)
        hit = ids >= 0
        w = np.zeros((H, W, 3))
        w[..., 1:] = bary
        w[..., 0] = 1 - bary.sum(-1)
        j = np.where(hit, self.ply2obj[np.maximum(ids, 0)], -1)
        seen = hit & (j >= 0)
        unseen = hit & (j < 0)
        if seen.any():
            uv = (w[seen][:, :, None] * self.obj_uv[j[seen]]).sum(1)        # (k, 2) obj 규약: 좌하단 원점
            img_id = self.obj_img[j[seen]]
            px = np.empty((seen.sum(), 3), np.uint8)
            for k, im in enumerate(self.obj_imgs):
                m = img_id == k
                if not m.any():
                    continue
                h, wd = im.shape[:2]
                xs = np.clip((uv[m, 0] * wd).astype(int), 0, wd - 1)
                ys = np.clip(((1 - uv[m, 1]) * h).astype(int), 0, h - 1)
                px[m] = im[ys, xs]
            rgb[seen] = px
        if unseen.any():
            slot = unseen_pos[ids[unseen]]
            ty, tx = self.texel_of(bary[unseen])
            rgb[unseen] = (np.clip(block[slot, ty, tx], 0, 1) * 255 + 0.5).astype(np.uint8)
        return rgb, self.unfilled_mask(ids, bary, unseen_pos, filled)


def grid_candidates(scene, V, core_ratio=0.6, n=(6, 3, 6), clearance=0.3):
    """Text2Room complete_mesh의 후보 샘플링을 따라 방 bbox 중심부 격자에서 카메라 위치를 뽑는다.
    메시와 clearance 이상 떨어지고(실내 빈 공간), 6방향 광선이 전부 메시에 맞는(방 안) 점만 남긴다."""
    lo, hi = V.min(0), V.max(0)
    c, ext = (lo + hi) / 2, (hi - lo) * core_ratio / 2
    axes = [np.linspace(c[i] - ext[i], c[i] + ext[i], n[i]) for i in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    dist = scene.compute_distance(o3d.core.Tensor(pts)).numpy()
    pts = pts[dist >= clearance]
    dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
    rays = np.concatenate([np.repeat(pts, 6, 0), np.tile(dirs, (len(pts), 1))], 1)
    hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(-1, 6)
    inside = np.isfinite(hit).all(1)
    return pts[inside].astype(np.float64)


# ─────────────── 메인 ───────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("--tag", default="", help="04_textured_<tag>")
    p.add_argument("--tsdf-tag", default=None, help="02_tsdf_mesh_<tag>. 기본은 --tag와 같음")
    p.add_argument("--scene-tag", default="", help="03_scene_<tag> (pose 변형일 때)")
    p.add_argument("--res", type=int, default=768, help="인페인팅 뷰 가로 해상도 (세로는 4:3)")
    p.add_argument("--fov", type=float, default=55.0, help="가상 카메라 수평 화각 (Text2Room 기본값)")
    p.add_argument("--min-faces", type=int, default=20, help="이보다 작은 덩어리는 건너뜀 (정점 색 유지)")
    p.add_argument("--max-mask-ratio", type=float, default=0.2, help="뷰의 마스크 비율 상한 (Text2Room max_inpaint_ratio)")
    p.add_argument("--min-hit-px", type=int, default=400, help="덩어리가 뷰에서 차지해야 하는 최소 픽셀 수")
    p.add_argument("--min-depth", type=float, default=0.3, help="뷰 깊이 하위 10%% 분위수 하한 (m). 벽에 붙은 뷰 배제")
    p.add_argument("--n-candidates", type=int, default=120, help="궤적에서 고르게 뽑는 후보 위치 수")
    p.add_argument("--grid-candidates", type=int, nargs=3, default=(6, 3, 6),
                   help="방 중심부 격자 후보 위치 수 (x y z). 궤적에서 안 보이는 가려진 덩어리용. 0 0 0이면 끔")
    p.add_argument("--passes", type=int, default=8,
                   help="목표마다 뷰를 바꿔 가며 미충전 텍셀을 채우는 최대 반복 횟수 (Text2Room complete_mesh 반복과 같은 역할)")
    p.add_argument("--min-gain", type=float, default=0.005, help="한 패스의 채움 증가량이 이보다 작으면 반복 종료")
    p.add_argument("--chunk-faces", type=int, default=500, help="이보다 큰 덩어리는 격자로 쪼개 뷰 목표로 삼는다")
    p.add_argument("--chunk-size", type=float, default=0.8, help="큰 덩어리를 쪼개는 격자 간격 (m)")
    p.add_argument("--refine-chunk", type=float, default=0.5, help="2패스부터 안 채운 면을 다시 묶는 격자 간격 (m)")
    p.add_argument("--refine-min-faces", type=int, default=5, help="2패스부터의 목표 최소 면 수")
    p.add_argument("--refine-min-hit-px", type=int, default=50, help="2패스부터 목표가 뷰에서 차지해야 하는 최소 픽셀 수")
    p.add_argument("--dilate-iters", type=int, default=2, help="마스크 7x7 dilate 횟수 (Text2Room 기본값)")
    p.add_argument("--border-kernel", type=int, default=7, help="깊이 불연속 경계 띠 폭 (NBF). 0이면 끔")
    p.add_argument("--debug", type=int, default=8, help="앞 N개 덩어리의 렌더/마스크/결과 저장")
    p.add_argument("--dry-run", action="store_true", help="LaMa 없이 뷰 선정과 렌더만 (환경 검증용)")
    p.add_argument("--results-root", type=Path, default=Path(__file__).parent / "results")
    a = p.parse_args()

    suffix = f"_{a.tag}" if a.tag else ""
    tsdf_tag = a.tag if a.tsdf_tag is None else a.tsdf_tag
    root = a.results_root / a.scene
    mesh_path = root / f"02_tsdf_mesh{'_' + tsdf_tag if tsdf_tag else ''}" / "mesh_tex.ply"
    obj_path = root / f"04_textured{suffix}" / "textured.obj"
    scene_dir = root / f"03_scene{'_' + a.scene_tag if a.scene_tag else ''}"
    out = root / f"045_inpaint{suffix}"
    for q in (mesh_path, obj_path, scene_dir):
        assert q.exists(), f"없음: {q}"
    out.mkdir(parents=True, exist_ok=True)
    dbg = out / "debug"
    dbg.mkdir(exist_ok=True)
    for f in dbg.glob("*.png"):
        f.unlink()

    W = a.res
    H = W * 3 // 4
    lw, lh = 384, 288  # 뷰 선정용 저해상 렌더 (작은 면이 점수 0으로 묻히지 않게)

    # 입력 로드
    mesh_tex = o3d.io.read_triangle_mesh(str(mesh_path))
    assert mesh_tex.has_vertex_colors(), "mesh_tex.ply에 정점 색 없음"
    V = np.asarray(mesh_tex.vertices)
    F = np.asarray(mesh_tex.triangles)
    C = np.asarray(mesh_tex.vertex_colors)
    loaded = trimesh.load(obj_path, process=False)
    geoms = [g for g in (loaded.geometry.values() if isinstance(loaded, trimesh.Scene) else [loaded]) if len(g.faces)]
    obj_uv, obj_img, obj_imgs = [], [], []
    for k, g in enumerate(geoms):
        mat = getattr(g.visual, "material", None)
        im = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)
        assert im is not None and g.visual.uv is not None, f"obj 서브메시 {k}에 텍스처/UV 없음"
        obj_imgs.append(np.asarray(im.convert("RGB")))
        obj_uv.append(np.asarray(g.visual.uv)[g.faces])          # (m, 3, 2)
        obj_img.append(np.full(len(g.faces), k))
    obj_uv, obj_img = np.concatenate(obj_uv), np.concatenate(obj_img)
    ply2obj = match_faces(mesh_tex, geoms)
    unseen = np.where(ply2obj < 0)[0]
    log(f"면 {len(F):,}, 미관측 {len(unseen):,} ({len(unseen) / len(F) * 100:.1f}%)")
    np.save(out / "faces.npy", unseen)

    # 미관측 면 아틀라스 (초기값 = 정점 색), 텍셀별 3D 점
    Fu = F[unseen]
    block = np.einsum("hwk,nkc->nhwc", cell_weights(CELL), C[Fu]).astype(np.float32)  # 초기값 = 정점 색
    P = texel_points(V, Fu, CELL)                                 # (n, CELL, CELL, 3)
    filled = np.zeros((len(Fu), CELL, CELL), bool)
    unseen_pos = np.full(len(F), -1)
    unseen_pos[unseen] = np.arange(len(unseen))                  # 면 id -> 아틀라스 칸 번호

    # 덩어리
    lab, sizes = face_components(Fu)

    def chunk(idx, chunk_size, min_faces):
        """면 묶음 idx(아틀라스 칸 번호)를 chunk_size 격자로 잘라 뷰 하나에 들어올 크기의 목표들로 만든다.
        min_faces 미만 조각은 가장 가까운 큰 조각에 합친다."""
        cen_k = V[Fu[idx]].mean(1)
        key = np.floor(cen_k / chunk_size).astype(int)
        _, bin_id = np.unique(key, axis=0, return_inverse=True)
        bins = [idx[bin_id == b] for b in range(bin_id.max() + 1)]
        big = [b for b in bins if len(b) >= min_faces]
        small = [b for b in bins if len(b) < min_faces]
        if not big:
            return [idx] if len(idx) >= min_faces else []
        big_c = np.array([V[Fu[b]].mean((0, 1)) for b in big])
        for b in small:
            j = np.argmin(np.linalg.norm(big_c - V[Fu[b]].mean((0, 1)), axis=1))
            big[j] = np.concatenate([big[j], b])
        return big

    # 1패스 목표: 덩어리 단위. 큰 덩어리(벽 한 면 크기)는 55도 뷰 하나에 안 들어오고 마스크 비율 상한에도
    # 걸리므로 chunk_size 격자로 잘라 뷰 하나에 들어올 크기로 제한한다.
    targets = []
    for k in np.argsort(-sizes):
        if sizes[k] < a.min_faces:
            continue
        idx = np.where(lab == k)[0]
        targets.extend([idx] if sizes[k] <= a.chunk_faces else chunk(idx, a.chunk_size, a.min_faces))
    targets.sort(key=lambda t: -len(t))
    log(f"덩어리 {len(sizes)}개, {a.min_faces}면 이상 {(sizes >= a.min_faces).sum()}개 "
        f"-> 뷰 목표 {len(targets)}개 (면 {sum(len(t) for t in targets):,}개, {a.chunk_faces}면 초과는 {a.chunk_size}m 격자로 분할)")

    cam_pos = load_cam_positions(scene_dir)
    cand = cam_pos[np.linspace(0, len(cam_pos) - 1, min(a.n_candidates, len(cam_pos))).astype(int)]
    R_ = Renderer(mesh_tex, obj_uv, obj_img, obj_imgs, ply2obj, C)
    grid = grid_candidates(R_.scene, V, n=tuple(a.grid_candidates)) if min(a.grid_candidates) > 0 else np.zeros((0, 3))
    cand = np.concatenate([cand, grid])
    log(f"후보 위치: 궤적 {len(cand) - len(grid)} + 격자 {len(grid)}")
    mesh_tex.compute_triangle_normals()
    FN = np.asarray(mesh_tex.triangle_normals)
    fc = V[F].mean(1)

    lama = None
    if not a.dry_run:
        from simple_lama_inpainting import SimpleLama
        lama = SimpleLama()
        log("LaMa 로드 완료")

    meta = {"components": [], "params": vars(a) | {"results_root": str(a.results_root)}}
    kern = np.ones((7, 7), np.uint8)
    t0 = time.time()
    n_dbg = 0
    # 패스마다 덩어리별로 "아직 반 이상 안 채워진 면"만 목표로 뷰를 새로 고른다.
    # 앞 패스가 채운 텍셀은 렌더에 그대로 들어가 LaMa의 문맥이 되고 마스크에서는 빠진다 (Text2Room 반복 완성과 같은 구조).
    for pas in range(a.passes):
      filled_before = filled.mean()
      min_remain = a.min_faces
      if pas > 0:
          # 1패스에서 한 뷰에 못 들어간 가장자리 면이나 흩어진 면은 원래 덩어리와 무관하게
          # 공간 격자로 다시 묶어 각각 뷰를 준다 (면 중심 패스). 작은 묶음도 채운다.
          left = np.where(filled.mean((1, 2)) < 0.5)[0]
          targets = chunk(left, a.refine_chunk, a.refine_min_faces) if len(left) else []
          targets.sort(key=lambda t: -len(t))
          min_remain = a.refine_min_faces
          log(f"패스 {pas + 1}: 안 채운 면 {len(left):,}개를 {a.refine_chunk}m 격자로 {len(targets)}개 목표로 재편")
      for ci, tgt in enumerate(targets):
        k = ci
        faces_k = unseen[tgt]
        slots_k = tgt
        remain = faces_k[filled[slots_k].mean((1, 2)) < 0.5]
        if len(remain) < min_remain:
            continue
        cen = fc[remain].mean(0)
        nrm = FN[remain].mean(0)
        coherent = np.linalg.norm(nrm) > 0.3          # 법선이 제각각인 덩어리(모서리 등)는 앞면 검사 생략
        in_k = np.zeros(len(F), bool)
        in_k[remain] = True

        # 뷰 선정: 후보 위치(궤적 + 격자)에서 남은 면을 가장 많이 보는 곳 (앞면에서, 마스크 비율과 깊이 조건)
        best = None
        for pos in cand:
            if (coherent and np.dot(pos - cen, nrm) <= 0) or not (0.4 <= np.linalg.norm(pos - cen) <= 6.0):
                continue
            R = look_at(pos, cen)
            ids, bary, t = R_.cast(pos, R, lw, lh, a.fov)
            hit = ids >= 0
            mask_ratio = R_.unfilled_mask(ids, bary, unseen_pos, filled).mean()
            if mask_ratio > a.max_mask_ratio or not hit.any() or np.quantile(t[hit], 0.1) < a.min_depth:
                continue
            score = int((hit & in_k[np.maximum(ids, 0)]).sum())
            if best is None or score > best[0]:
                best = (score, pos, R)
        rec = {"pass": pas, "target": int(k), "faces": int(len(faces_k)), "faces_remaining": int(len(remain))}
        need_px = a.min_hit_px if pas == 0 else a.refine_min_hit_px
        if best is None or best[0] * (W * H) / (lw * lh) < need_px:
            rec["status"] = "no_view"
            meta["components"].append(rec)
            continue
        score, pos, R = best

        # 렌더 + 마스크
        ids, bary, t = R_.cast(pos, R, W, H, a.fov)
        rgb, um = R_.shade(ids, bary, block, filled, unseen_pos)
        mask = (um * 255).astype(np.uint8)
        mask = cv2.dilate(mask, kern, iterations=a.dilate_iters)
        depth = np.where(ids >= 0, t, 0)

        if lama is None:
            res = rgb
        else:
            res = np.asarray(lama(Image.fromarray(rgb), Image.fromarray(mask).convert("L")))[:H, :W]

        # 깊이 불연속 경계 띠 (NBF): 이 뷰에서는 안 쓰고 다른 뷰에 양보
        border = np.zeros((H, W), bool)
        bk = a.border_kernel if pas == 0 else (3 if pas == 1 else 0)   # 다단계 NBF: 7 -> 3 -> 0
        if bk > 0:
            d = depth.copy()
            gx = np.abs(np.diff(d, axis=1, prepend=d[:, :1]))
            gy = np.abs(np.diff(d, axis=0, prepend=d[:1]))
            edge = ((gx > 0.05 * np.maximum(d, 1e-3)) | (gy > 0.05 * np.maximum(d, 1e-3)) | (ids < 0)).astype(np.uint8)
            border = cv2.dilate(edge, np.ones((bk,) * 2, np.uint8)) > 0

        # 역투영: 이 뷰에 보이는 모든 미관측 면의 미충전 텍셀
        vis_faces = np.unique(ids[(ids >= 0) & (ply2obj[np.maximum(ids, 0)] < 0)])
        slots = unseen_pos[vis_faces]
        pts = P[slots].reshape(-1, 3)
        Xc = (pts - pos) @ R.T
        fx, fy, cx, cy = intrinsics(W, H, a.fov)
        z = Xc[:, 2]
        ok = z > 1e-4
        px = np.where(ok, Xc[:, 0] / np.maximum(z, 1e-4) * fx + cx, -1)
        py = np.where(ok, Xc[:, 1] / np.maximum(z, 1e-4) * fy + cy, -1)
        xi, yi = px.astype(int), py.astype(int)
        ok &= (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        xi, yi = np.clip(xi, 0, W - 1), np.clip(yi, 0, H - 1)
        # 가림 검사는 깊이로 한다 (PointDreamer get_point_validation_by_depth와 같은 방식).
        # 면 id 일치로 하면 삼각형이 픽셀 몇 개 크기라 경계 텍셀이 이웃 면에 떨어져 대부분 탈락한다.
        # cast()의 광선 방향은 카메라 z=1로 정규화하지 않았으므로 t_hit는 카메라 깊이 Z와 같다.
        # 삼각형이 픽셀 몇 개 크기라 텍셀이 떨어진 픽셀의 중심 광선은 이웃 면이나 깊이 경계를 맞출 수 있다.
        # 3x3 이웃 중 하나라도 깊이가 맞으면 가려지지 않은 것으로 본다.
        tol = np.maximum(0.02, 0.02 * z)
        dok = np.zeros(len(z), bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = np.clip(yi + dy, 0, H - 1), np.clip(xi + dx, 0, W - 1)
                dok |= np.abs(t[yy, xx] - z) <= tol
        n_in = int(ok.sum())
        ok &= dok
        n_depth = n_in - int(ok.sum())
        ok &= ~border[yi, xi]
        n_border = n_in - n_depth - int(ok.sum())
        ok &= ~filled[slots].reshape(-1)
        sel = np.where(ok)[0]
        col = res[yi[sel], xi[sel]].astype(np.float32) / 255
        bslot = np.repeat(slots, CELL * CELL)[sel]
        tix = sel % (CELL * CELL)
        block[bslot, tix // CELL, tix % CELL] = col
        filled[bslot, tix // CELL, tix % CELL] = True

        rec.update({"status": "ok", "view_pos": pos.round(3).tolist(), "hit_px_lowres": score,
                    "mask_ratio": float((mask > 0).mean()), "texels_written": int(len(sel)),
                    "texels_in_view": n_in, "rejected_depth": n_depth, "rejected_border": n_border,
                    "border_kernel": bk})
        meta["components"].append(rec)
        if n_dbg < a.debug:
            Image.fromarray(rgb).save(dbg / f"p{pas}_c{ci:03d}_render.png")
            Image.fromarray(mask).save(dbg / f"p{pas}_c{ci:03d}_mask.png")
            Image.fromarray(res).save(dbg / f"p{pas}_c{ci:03d}_inpainted.png")
            n_dbg += 1
        if ci % 20 == 0:
            log(f"패스 {pas + 1}/{a.passes} 목표 {ci + 1}/{len(targets)} (남은 면 {len(remain)}, "
                f"마스크 {rec['mask_ratio'] * 100:.0f}%, 텍셀 {len(sel):,}) {time.time() - t0:.0f}s")
      log(f"패스 {pas + 1} 끝: 미관측 텍셀 {filled.mean() * 100:.1f}% 채움")
      if filled.mean() - filled_before < a.min_gain:
          log(f"이번 패스 증가량 {(filled.mean() - filled_before) * 100:.2f}%p < {a.min_gain * 100:.1f}%p, 반복 종료")
          break

    atlas = blocks_to_atlas(block, CELL)
    Image.fromarray(atlas).save(out / "tex_unseen.png")
    n_ok = len({r["target"] for r in meta["components"] if r["status"] == "ok"})
    fill_ratio = float(filled.mean())
    meta.update({"n_unseen_faces": int(len(unseen)), "n_targets": len(targets),
                 "n_targets_inpainted": n_ok, "texel_fill_ratio": fill_ratio,
                 "face_fill_ratio": float((filled.mean((1, 2)) >= 0.5).mean()), "dry_run": a.dry_run})
    json.dump(meta, open(out / "meta.json", "w"), indent=2, ensure_ascii=False)
    log(f"완료: 목표 {n_ok}/{len(targets)} 인페인팅, 미관측 텍셀 {fill_ratio * 100:.1f}% 채움 "
        f"(나머지는 정점 색). {out / 'tex_unseen.png'}")


if __name__ == "__main__":
    main()
