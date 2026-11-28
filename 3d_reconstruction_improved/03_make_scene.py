"""[3단계] texrecon 입력 씬 구성 + 좌표계 정합 검증.

texrecon은 "이미지 + 같은 이름의 .cam 파일" 폴더를 씬으로 받는다 (MVE 카메라 형식).
.cam 형식 (https://github.com/nmoehrle/mvs-texturing):
  줄1: tx ty tz R00 R01 R02 R10 R11 R12 R20 R21 R22   (world-to-camera, x_cam = R x_world + t)
  줄2: f d0 d1 paspect ppx ppy
       f = 초점거리(px) / max(W, H),  paspect = fy/fx,  ppx = cx/W,  ppy = cy/H
카메라 규약은 CV 표준(+z 전방, y 아래). 우리의 poses_refined는 c2w CV 규약이므로
(Open3D TSDF integrate에 inv(pose)를 그대로 쓰는 것으로 검증됨) w2c = inv(pose)를 쓴다.

검증: mesh_tex를 RaycastingScene에 넣고 표본 프레임의 pose로 depth를 렌더해
LiDAR 실측 depth와 비교한다. 좌표계가 틀리면 오차가 수십 %로 커지므로 확실히 걸린다.
검증 실패 시 04로 진행 금지 (텍스처가 통째로 어긋난 상태로 나온다).

사용: python 03_make_scene.py <scan_dir> --scene home
출력: results/<scene>/03_scene/frame_XXXXXX.jpg + .cam, validation.json
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

VALIDATE = {"n_frames": 6, "max_median_rel_err": 0.08, "min_inlier_ratio": 0.6, "inlier_rel_err": 0.10}


def log(msg):
    print(f"[scene] {msg}", flush=True)


def load_poses(csv_path: Path):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    poses = {}
    for row in data:
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(row[5:9]).as_matrix()
        T[:3, 3] = row[2:5]
        poses[int(row[1])] = T
    return poses


def load_lidar_depth(scan: Path, frame: int):
    depth = cv2.imread(str(scan / "depth" / f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
    if depth is None:
        return None
    d = depth.astype(np.float32) / 1000.0
    cp = scan / "confidence" / f"{frame:06d}.png"
    if cp.exists():
        conf = cv2.imread(str(cp), cv2.IMREAD_UNCHANGED)
        d[conf < 2] = 0.0
    return d


def write_cam(path: Path, w2c: np.ndarray, fx, fy, cx, cy, w, h):
    t = w2c[:3, 3]
    R = w2c[:3, :3]
    f_norm = fx / max(w, h)
    line1 = " ".join(f"{v:.9f}" for v in [t[0], t[1], t[2], *R.flatten()])
    line2 = f"{f_norm:.9f} 0 0 {fy / fx:.9f} {cx / w:.9f} {cy / h:.9f}"
    path.write_text(line1 + "\n" + line2 + "\n")


def validate(mesh_path: Path, scan: Path, poses: dict, frames: list, intrinsics: dict, sizes: dict):
    (rgb_w, rgb_h), (depth_w, depth_h) = sizes["rgb"], sizes["depth"]
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, VALIDATE["n_frames"]).astype(int)]
    results = []
    for c in picks:
        fx, fy, cx, cy = intrinsics[c]
        sx, sy = depth_w / rgb_w, depth_h / rgb_h
        K_d = o3d.core.Tensor([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]],
                              dtype=o3d.core.Dtype.Float64)
        w2c = o3d.core.Tensor(np.linalg.inv(poses[c]), dtype=o3d.core.Dtype.Float64)
        rays = scene.create_rays_pinhole(K_d, w2c, depth_w, depth_h)
        hit = scene.cast_rays(rays)
        t_hit = hit["t_hit"].numpy().reshape(depth_h, depth_w)

        # z-depth 변환: 교차점 = origin + t_hit * dir(원시 벡터) 이므로
        # z = t_hit * (dir · forward). 방향벡터를 정규화하면 안 됨 (t_hit 단위가 |dir| 기준)
        dirs = rays.numpy()[..., 3:].reshape(depth_h, depth_w, 3)
        forward = poses[c][:3, 2]  # CV 규약: c2w의 z열이 전방
        z_render = t_hit * (dirs @ forward)

        d_lidar = load_lidar_depth(scan, c)
        valid = (d_lidar > 0.3) & np.isfinite(z_render) & (z_render > 0.3)
        if valid.sum() < 500:
            results.append({"frame": c, "usable": False})
            continue
        rel = np.abs(z_render[valid] - d_lidar[valid]) / d_lidar[valid]
        results.append({
            "frame": c, "usable": True,
            "median_rel_err": float(np.median(rel)),
            "inlier_ratio": float(np.mean(rel < VALIDATE["inlier_rel_err"])),
            "n_valid_px": int(valid.sum()),
        })
        log(f"  frame {c:06d}: 중앙 상대오차 {np.median(rel)*100:.1f}%, "
            f"inlier {np.mean(rel < VALIDATE['inlier_rel_err'])*100:.0f}%")

    usable = [r for r in results if r["usable"]]
    assert usable, "검증 가능한 프레임 없음"
    med = float(np.median([r["median_rel_err"] for r in usable]))
    inl = float(np.median([r["inlier_ratio"] for r in usable]))
    passed = med <= VALIDATE["max_median_rel_err"] and inl >= VALIDATE["min_inlier_ratio"]
    return {"passed": passed, "median_rel_err": med, "inlier_ratio": inl, "frames": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scan_dir", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--tsdf-tag", default="", help="02_tsdf_mesh_<tag>를 쓸 때 지정")
    parser.add_argument("--poses", choices=["refined", "colormap"], default="refined",
                        help="colormap은 016_color_map_opt가 만든 보정 pose 사용")
    parser.add_argument("--results-root", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    scan = args.scan_dir

    prep = args.results_root / args.scene / "01_preprocess"
    tsdf = args.results_root / args.scene / f"02_tsdf_mesh{'_' + args.tsdf_tag if args.tsdf_tag else ''}"
    assert (prep / "frames_selected.csv").exists(), "01_preprocess 먼저 실행"
    assert (tsdf / "mesh_tex.ply").exists(), f"02_tsdf_mesh 먼저 실행 ({tsdf})"

    # .cam 내용은 pose에만 좌우되므로 pose 변형별로 폴더를 나눈다. 한 폴더를 공유하면
    # 나중에 돌린 변형이 .cam을 덮어써서, 04가 옛 검증 결과로 새 pose를 텍스처링하게 된다.
    out = args.results_root / args.scene / f"03_scene{'_colormap' if args.poses == 'colormap' else ''}"
    out.mkdir(parents=True, exist_ok=True)
    # texrecon은 이 폴더의 모든 이미지와 .cam 쌍을 씬으로 읽는다. 이전 실행이 남긴 프레임을
    # 지우지 않으면 두 실행의 합집합으로 텍스처링된다 (validation*.json은 태그별이라 보존)
    for old in list(out.glob("frame_*.jpg")) + list(out.glob("frame_*.cam")):
        old.unlink()

    with open(prep / "meta.json") as fp:
        meta = json.load(fp)
    sizes = {"rgb": tuple(meta["rgb_size"]), "depth": tuple(meta["depth_size"])}
    rgb_w, rgb_h = sizes["rgb"]

    pose_csv = prep / ("poses_colormap.csv" if args.poses == "colormap" else "poses_refined.csv")
    assert pose_csv.exists(), f"{pose_csv} 없음 (colormap이면 016_color_map_opt 먼저 실행)"
    log(f"pose: {pose_csv.name}")
    poses = load_poses(pose_csv)

    frames, intrinsics = [], {}
    with open(prep / "frames_selected.csv") as fp:
        next(fp)
        for line in fp:
            f, src, fx, fy, cx, cy = line.strip().split(",")
            c = int(f)
            frames.append(c)
            intrinsics[c] = (float(fx), float(fy), float(cx), float(cy))

    n = 0
    for c in frames:
        img_src = prep / "images" / f"frame_{c:06d}.jpg"
        if not img_src.exists() or c not in poses:
            continue
        dst = out / f"frame_{c:06d}.jpg"
        if not dst.exists():
            try:
                dst.symlink_to(img_src.resolve())
            except OSError:
                shutil.copy(img_src, dst)
        fx, fy, cx, cy = intrinsics[c]
        write_cam(out / f"frame_{c:06d}.cam", np.linalg.inv(poses[c]), fx, fy, cx, cy, rgb_w, rgb_h)
        n += 1
    log(f"씬 구성 완료: 이미지+cam {n}쌍")

    log("좌표계 정합 검증 (mesh 투영 depth vs LiDAR depth)")
    report = validate(tsdf / "mesh_tex.ply", scan, poses, [c for c in frames if c in poses],
                      intrinsics, sizes)
    # 변형별로 따로 남긴다. 한 파일에 쓰면 다음 변형이 덮어써서 06 비교표가 같은 값을 반복한다
    val_path = out / f"validation{'_' + args.tsdf_tag if args.tsdf_tag else ''}.json"
    with open(val_path, "w") as fp:
        json.dump(report, fp, indent=2)

    if not report["passed"]:
        log(f"검증 실패: 중앙 상대오차 {report['median_rel_err']*100:.1f}% "
            f"(기준 {VALIDATE['max_median_rel_err']*100:.0f}%), "
            f"inlier {report['inlier_ratio']*100:.0f}% (기준 {VALIDATE['min_inlier_ratio']*100:.0f}%)")
        log("좌표계 또는 pose 문제. 04로 진행하지 말 것.")
        raise SystemExit(1)
    log(f"검증 통과: 중앙 상대오차 {report['median_rel_err']*100:.1f}%, "
        f"inlier {report['inlier_ratio']*100:.0f}%")
    log(f"다음: bash 04_texture.sh {args.scene}"
        + (f" --tag {args.tsdf_tag}" if args.tsdf_tag else "")
        + (" --poses colormap" if args.poses == "colormap" else ""))


if __name__ == "__main__":
    main()
