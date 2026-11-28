"""[2단계] TSDF 재구성 + cleanup + 텍스처용 단순화.

improve_ver3/15_tsdf_mesh.py의 검증 로직 내장. LiDAR 실측 depth를 보정 pose로 융합한다.
추가: 텍스처링용 mesh_tex.ply (quadric decimation 단순화. texrecon 속도와
아틀라스 조각 수를 줄이고, 색 디테일은 텍스처가 담당하므로 형상 손실 영향 작음)

입력: <scan_dir> + results/<scene>/01_preprocess/ (poses_refined.csv)
출력: results/<scene>/02_tsdf_mesh/
  mesh_raw.ply   무가공
  mesh.ply       cleanup 적용
  mesh_tex.ply   cleanup + 단순화 (03/04 텍스처링 입력)

사용: python 02_tsdf_mesh.py <scan_dir> --scene home [--target-faces 300000]
     python 02_tsdf_mesh.py <scan_dir> --scene home --depth-source sr --sr-model promptda \
         --voxel 0.008 --tag promptda
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial.transform import Rotation

MAX_DEPTH = 20.0

TSDF = {"voxel_size": 0.015, "sdf_trunc": 0.05, "confidence": 2}
FILTER = {"abs_thresh": 0.03, "rel_thresh": 0.04, "edge_dilate": 1, "min_region": 20}
CLEAN = {"min_component_tri": 100}


def log(msg):
    print(f"[tsdf] {msg}", flush=True)


def load_poses(csv_path: Path):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    poses = {}
    for row in data:
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(row[5:9]).as_matrix()
        T[:3, 3] = row[2:5]
        poses[int(row[1])] = T
    return poses


def filter_depth(d: np.ndarray) -> np.ndarray:
    H, W = d.shape
    grad = np.zeros_like(d)

    def acc(a_sl, b_sl):
        da, db = d[a_sl], d[b_sl]
        diff = np.where((da > 0) & (db > 0), np.abs(da - db), 0.0)
        grad[a_sl] = np.maximum(grad[a_sl], diff)
        grad[b_sl] = np.maximum(grad[b_sl], diff)

    acc((slice(0, H - 1), slice(None)), (slice(1, H), slice(None)))
    acc((slice(None), slice(0, W - 1)), (slice(None), slice(1, W)))
    edge = (grad > np.maximum(FILTER["abs_thresh"], FILTER["rel_thresh"] * d)) & (d > 0)
    k = 2 * FILTER["edge_dilate"] + 1
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    d = np.where(edge, 0.0, d)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((d > 0).astype(np.uint8), connectivity=8)
    small = np.where(stats[:, cv2.CC_STAT_AREA] < FILTER["min_region"])[0]
    if len(small):
        d = np.where(np.isin(labels, small), 0.0, d)
    return d


def load_depth(scan: Path, frame: int):
    depth = cv2.imread(str(scan / "depth" / f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
    if depth is None:
        return None
    d = depth.astype(np.float32) / 1000.0
    cp = scan / "confidence" / f"{frame:06d}.png"
    if cp.exists():
        conf = cv2.imread(str(cp), cv2.IMREAD_UNCHANGED)
        d[conf < TSDF["confidence"]] = 0.0
    return filter_depth(d)


def load_sr_depth(sr_dir: Path, frame: int):
    """015가 만든 초해상 depth. confidence 필터와 flying pixel 필터는 걸지 않는다.

    confidence는 015에서 이미 반영됐고, flying pixel 필터는 경계를 두껍게 지우는 방식이라
    초해상으로 살린 경계 디테일을 도로 깎아낸다."""
    depth = cv2.imread(str(sr_dir / f"frame_{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
    return None if depth is None else depth.astype(np.float32) / 1000.0


def cleanup(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    tri_clusters, cluster_n, _ = mesh.cluster_connected_triangles()
    cluster_n = np.asarray(cluster_n)
    small = cluster_n[np.asarray(tri_clusters)] < CLEAN["min_component_tri"]
    mesh.remove_triangles_by_mask(small.tolist())
    mesh.remove_unreferenced_vertices()
    log(f"cleanup: 파편 삼각형 {int(small.sum()):,}개 제거")
    return mesh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scan_dir", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--target-faces", type=int, default=300_000)
    parser.add_argument("--depth-source", choices=["raw", "sr"], default="raw",
                        help="raw는 LiDAR 원본, sr은 015_depth_sr 출력")
    parser.add_argument("--sr-model", default="promptda", help="--depth-source sr일 때 쓸 모델 폴더명")
    parser.add_argument("--voxel", type=float, default=None,
                        help=f"TSDF 복셀 크기(m). 기본 {TSDF['voxel_size']}. SR depth면 더 작게 줄 수 있다")
    parser.add_argument("--sdf-trunc", type=float, default=None,
                        help="TSDF 절단거리(m). 기본은 복셀의 %.1f배로 자동 (기본 조합의 비율 유지)"
                             % (TSDF["sdf_trunc"] / TSDF["voxel_size"]))
    parser.add_argument("--frame-list", type=Path, default=None,
                        help="통합할 프레임 번호 파일. A/B 비교 시 같은 프레임 집합을 쓰려고 사용")
    parser.add_argument("--tag", default="", help="출력 폴더 접미사 (02_tsdf_mesh_<tag>)")
    parser.add_argument("--results-root", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    scan = args.scan_dir

    prep = args.results_root / args.scene / "01_preprocess"
    assert (prep / "poses_refined.csv").exists(), "01_preprocess 먼저 실행"
    with open(prep / "meta.json") as fp:
        meta = json.load(fp)
    rgb_offset = int(meta["rgb_offset"])
    rgb_w, rgb_h = meta["rgb_size"]
    depth_w, depth_h = meta["depth_size"]

    sr_dir = None
    if args.depth_source == "sr":
        sr_root = args.results_root / args.scene / "015_depth_sr" / args.sr_model
        assert (sr_root / "meta.json").exists(), f"015_depth_sr 먼저 실행 ({sr_root})"
        with open(sr_root / "meta.json") as fp:
            depth_w, depth_h = json.load(fp)["sr_size"]
        sr_dir = sr_root / "depths"
        log(f"SR depth 사용: {sr_dir} ({depth_w}x{depth_h})")

    # 복셀을 줄이면 절단거리도 같이 줄여야 한다. 고정해두면 복셀 대비 절단거리가 커져
    # 표면이 과하게 뭉개지고, 초해상으로 얻은 디테일이 상쇄된다.
    trunc_ratio = TSDF["sdf_trunc"] / TSDF["voxel_size"]
    if args.voxel:
        TSDF["voxel_size"] = args.voxel
        TSDF["sdf_trunc"] = args.voxel * trunc_ratio
    if args.sdf_trunc:
        TSDF["sdf_trunc"] = args.sdf_trunc
    log(f"복셀 {TSDF['voxel_size']:.4f}m, sdf_trunc {TSDF['sdf_trunc']:.4f}m "
        f"({TSDF['sdf_trunc'] / TSDF['voxel_size']:.1f}배)")

    out = args.results_root / args.scene / f"02_tsdf_mesh{'_' + args.tag if args.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)

    K = np.loadtxt(scan / "camera_matrix.csv", delimiter=",")
    poses = load_poses(prep / "poses_refined.csv")
    if sr_dir is not None:
        depth_frames = {int(f.stem.split("_")[1]) for f in sr_dir.glob("frame_*.png")}
    else:
        depth_frames = {int(f.stem) for f in (scan / "depth").glob("*.png")}
    common = sorted(set(poses) & depth_frames)
    if args.frame_list:
        wanted = {int(line) for line in args.frame_list.read_text().split()}
        common = [c for c in common if c in wanted]
    log(f"통합 대상 {len(common)}프레임")

    sx, sy = depth_w / rgb_w, depth_h / rgb_h
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        depth_w, depth_h, K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=TSDF["voxel_size"],
        sdf_trunc=TSDF["sdf_trunc"],
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

    # CAP_PROP_FRAME_COUNT는 컨테이너 메타데이터라 인덱스가 없는 mp4에서 0이나 실제보다 작은 값이
    # 나온다. 그 값으로 상한을 걸면 통합이 통째로 비어버리므로, 아래 읽기 루프의 EOF 처리에 맡긴다.
    cap = cv2.VideoCapture(str(scan / "rgb.mp4"))
    video_idx, bgr, integrated = -1, None, 0
    for c in common:
        k = c - rgb_offset
        if k < 0:
            continue
        while video_idx < k:
            ret, frame = cap.read()
            if not ret:
                break
            video_idx += 1
            bgr = frame
        if video_idx != k or bgr is None:
            break
        rgb_small = np.asarray(Image.fromarray(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((depth_w, depth_h), resample=Image.BILINEAR))
        d = load_sr_depth(sr_dir, c) if sr_dir is not None else load_depth(scan, c)
        if d is None:
            continue
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb_small), o3d.geometry.Image(d),
            depth_scale=1.0, depth_trunc=MAX_DEPTH, convert_rgb_to_intensity=False)
        volume.integrate(rgbd, intrinsic, np.linalg.inv(poses[c]))
        integrated += 1
        if integrated % 500 == 0:
            log(f"  {integrated}/{len(common)} 통합")
    cap.release()
    log(f"통합 완료 {integrated}프레임")

    mesh = volume.extract_triangle_mesh()
    del volume
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / "mesh_raw.ply"), mesh)

    mesh = cleanup(mesh)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh)
    log(f"mesh.ply: 정점 {len(mesh.vertices):,}, 삼각형 {len(mesh.triangles):,}")

    mesh_tex = mesh.simplify_quadric_decimation(target_number_of_triangles=args.target_faces)
    mesh_tex.remove_degenerate_triangles()
    mesh_tex.remove_unreferenced_vertices()
    mesh_tex.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / "mesh_tex.ply"), mesh_tex)
    log(f"mesh_tex.ply: 정점 {len(mesh_tex.vertices):,}, 삼각형 {len(mesh_tex.triangles):,}")

    with open(out / "meta.json", "w") as fp:
        json.dump({
            "depth_source": args.depth_source,
            "sr_model": args.sr_model if args.depth_source == "sr" else None,
            "depth_size": [depth_w, depth_h],
            "voxel_size": TSDF["voxel_size"], "sdf_trunc": TSDF["sdf_trunc"],
            "n_integrated": integrated,
            "n_vertices": len(mesh.vertices), "n_triangles": len(mesh.triangles),
            "n_triangles_tex": len(mesh_tex.triangles),
        }, fp, indent=2)

    # 크기 기준 검사는 방 크기와 촬영 길이에 따라 달라지므로, 비어 있는지만 본다
    assert len(mesh.triangles) > 0, "mesh가 비어 있음 (pose 또는 depth 확인)"
    assert len(mesh_tex.triangles) > 0, "단순화 결과가 비어 있음"
    log(f"완료: {out}")


if __name__ == "__main__":
    main()
