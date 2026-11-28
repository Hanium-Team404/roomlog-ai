"""[5단계] 텍스처 obj → usdz 패키징.

texrecon 출력(textured.obj + mtl + 아틀라스 png)을 USD 스테이지로 구성해 usdz로 패키징한다.
MaterialBindingAPI를 정식 적용해 규격을 지킨다 (Polycam usdz가 내던 경고 없음).
좌표계: ARKit world가 y-up이므로 스테이지 upAxis Y, 단위 미터.

미관측 면 처리:
  texrecon이 어느 사진에도 못 본 면(04에서 --keep_unseen_faces 없이 돌려 obj에서 빠진 면)을
  mesh_tex.ply에서 찾아, TSDF가 전체 프레임으로 융합해 둔 정점 색을 작은 텍스처에 구워 입힌다.
  정점 색(displayColor)을 그대로 넣지 않는 이유: AR QuickLook이 displayColor를 쓰지 않아
  핑크로 나온다 (Apple 개발자 포럼 thread/691674). 텍스처로 구워야 보인다.

사용: python 05_make_usdz.py <scene> [--tag T] [--tsdf-tag T]
출력: results/<scene>/05_usdz/<scene>.usdz  → 아이폰 QuickLook으로 판정
"""

import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils
from texlib import CELL, bake_vertex_colors, atlas_uv, unseen_faces


def log(msg):
    print(f"[usdz] {msg}", flush=True)


def add_unseen_mesh(stage, mesh_tex: o3d.geometry.TriangleMesh, face_idx: np.ndarray, tex_dir: Path,
                    atlas: np.ndarray | None = None):
    V = np.asarray(mesh_tex.vertices)
    C = np.asarray(mesh_tex.vertex_colors)
    F = np.asarray(mesh_tex.triangles)[face_idx]
    used, F_local = np.unique(F, return_inverse=True)
    F_local = F_local.reshape(-1, 3)
    if atlas is None:
        img, uv = bake_vertex_colors(V, C, F, CELL)
    else:
        img, uv = atlas, atlas_uv(len(F), CELL)
        ref = bake_vertex_colors(V, C, F, CELL)[0]
        assert img.shape == ref.shape and img.dtype == np.uint8, f"045 아틀라스 크기 불일치 {img.shape} vs {ref.shape}"
    tex_path = tex_dir / "tex_unseen.png"
    Image.fromarray(img).save(tex_path)

    mesh = UsdGeom.Mesh.Define(stage, "/Room/mesh_unseen")
    mesh.CreatePointsAttr(V[used].tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(F_local))
    mesh.CreateFaceVertexIndicesAttr(F_local.flatten().tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    sub = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V[used]), o3d.utility.Vector3iVector(F_local))
    sub.compute_vertex_normals()
    mesh.CreateNormalsAttr(np.asarray(sub.vertex_normals, dtype=np.float32).tolist())
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(uv.tolist())

    material = UsdShade.Material.Define(stage, "/Room/materials/mat_unseen")
    surface = UsdShade.Shader.Define(stage, "/Room/materials/mat_unseen/surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    reader = UsdShade.Shader.Define(stage, "/Room/materials/mat_unseen/stReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, "/Room/materials/mat_unseen/diffuseTex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("textures/tex_unseen.png")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)
    return img.shape


def add_mesh(stage, idx: int, geom: trimesh.Trimesh, tex_dir: Path):
    mesh = UsdGeom.Mesh.Define(stage, f"/Room/mesh_{idx}")
    mesh.CreatePointsAttr(geom.vertices.tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(geom.faces))
    mesh.CreateFaceVertexIndicesAttr(geom.faces.flatten().tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    # 법선을 명시한다. 안 적으면 뷰어가 알아서 만드는데, 렌더러에 따라 면 단위로 잡아서
    # 삼각형 경계가 그대로 드러난다 (각짐을 줄이는 게 목표이므로 부드러운 정점 법선을 넣는다)
    mesh.CreateNormalsAttr(np.asarray(geom.vertex_normals, dtype=np.float32).tolist())
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    material = UsdShade.Material.Define(stage, f"/Room/materials/mat_{idx}")
    surface = UsdShade.Shader.Define(stage, f"/Room/materials/mat_{idx}/surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", Sdf.ValueTypeNames.Token))

    # trimesh는 obj 재질을 SimpleMaterial(.image) 또는 PBRMaterial(.baseColorTexture)로 싣는다.
    # 한쪽만 보면 버전에 따라 텍스처를 놓치고 조용히 회색 메시가 된다.
    tm_material = getattr(geom.visual, "material", None)
    image = getattr(tm_material, "image", None) or getattr(tm_material, "baseColorTexture", None)
    uv = getattr(geom.visual, "uv", None)

    if image is not None and uv is not None and len(uv) == len(geom.vertices):
        # UV + 텍스처
        pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(np.asarray(uv, dtype=np.float32).tolist())

        tex_path = tex_dir / f"tex_{idx}.png"
        image.save(tex_path)

        reader = UsdShade.Shader.Define(stage, f"/Room/materials/mat_{idx}/stReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

        tex = UsdShade.Shader.Define(stage, f"/Room/materials/mat_{idx}/diffuseTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"textures/tex_{idx}.png")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        textured = True
    else:
        # 미관측 면 등 텍스처 없는 서브메시: 단색
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.6, 0.6, 0.6))
        textured = False

    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)
    return textured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene")
    parser.add_argument("--tag", default="", help="04_textured_<tag>를 쓸 때 지정")
    parser.add_argument("--tsdf-tag", default=None,
                        help="미관측 면 색을 가져올 02_tsdf_mesh_<tag>. 기본은 --tag와 같음. "
                             "pose 변형(colormap)처럼 메시는 무태그인 경우 빈 문자열을 준다")
    parser.add_argument("--no-inpaint", action="store_true",
                        help="045 인페인팅 아틀라스가 있어도 무시하고 TSDF 정점 색으로 굽는다 (A/B용)")
    parser.add_argument("--results-root", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()

    suffix = f"_{args.tag}" if args.tag else ""
    tsdf_tag = args.tag if args.tsdf_tag is None else args.tsdf_tag
    obj_path = args.results_root / args.scene / f"04_textured{suffix}" / "textured.obj"
    mesh_path = args.results_root / args.scene / f"02_tsdf_mesh{'_' + tsdf_tag if tsdf_tag else ''}" / "mesh_tex.ply"
    assert obj_path.exists(), f"04_texture.sh 먼저 실행 ({obj_path})"
    assert mesh_path.exists(), f"mesh_tex.ply 없음 ({mesh_path})"
    out_dir = args.results_root / args.scene / "05_usdz"
    out_dir.mkdir(parents=True, exist_ok=True)
    usdz_path = out_dir / f"{args.scene}{suffix}.usdz"

    log(f"obj 로드: {obj_path}")
    loaded = trimesh.load(obj_path, process=False)
    geoms = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
    log(f"서브메시 {len(geoms)}개 (재질/아틀라스별)")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "textures").mkdir()
        stage = Usd.Stage.CreateNew(str(tmp / "scene.usda"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/Room")
        stage.SetDefaultPrim(root.GetPrim())

        n_textured = 0
        for i, g in enumerate(geoms):
            if len(g.faces) == 0:
                continue
            n_textured += add_mesh(stage, i, g, tmp / "textures")
        log(f"USD 구성 완료: 텍스처 서브메시 {n_textured}개 / 전체 {len(geoms)}개")
        if n_textured == 0:
            log("실패: 텍스처가 하나도 연결되지 않음. obj/mtl 로드 문제")
            sys.exit(1)

        mesh_tex = o3d.io.read_triangle_mesh(str(mesh_path))
        assert mesh_tex.has_vertex_colors(), f"{mesh_path}에 정점 색이 없음"
        missing = unseen_faces(mesh_tex, geoms)
        n_obj = sum(len(g.faces) for g in geoms)
        log(f"미관측 면: {len(missing):,} / {len(mesh_tex.triangles):,} "
            f"(obj 면 {n_obj:,}, 비율 {len(missing) / len(mesh_tex.triangles) * 100:.1f}%)")
        if len(missing):
            # 045가 LaMa로 채운 아틀라스가 있으면 그것을, 없으면 정점 색을 굽는다.
            atlas = None
            inpaint_dir = args.results_root / args.scene / f"045_inpaint{suffix}"
            if not args.no_inpaint and (inpaint_dir / "tex_unseen.png").exists():
                faces_saved = np.load(inpaint_dir / "faces.npy")
                assert np.array_equal(faces_saved, missing), \
                    "045의 면 목록이 현재 obj와 다름. 04를 다시 돌렸다면 045도 다시 돌릴 것"
                atlas = np.asarray(Image.open(inpaint_dir / "tex_unseen.png").convert("RGB"))
            shape = add_unseen_mesh(stage, mesh_tex, missing, tmp / "textures", atlas)
            n_textured += 1
            src = "045 LaMa 인페인팅 아틀라스" if atlas is not None else "TSDF 정점 색"
            log(f"미관측 면 채움: {src}, 아틀라스 {shape[1]}x{shape[0]}, 면당 {CELL}x{CELL} 텍셀")
        stage.GetRootLayer().Save()

        ok = UsdUtils.CreateNewUsdzPackage(str(tmp / "scene.usda"), str(usdz_path))
        assert ok, "usdz 패키징 실패"

    with zipfile.ZipFile(usdz_path) as z:
        names = z.namelist()
    n_tex_packed = sum(1 for n in names if n.endswith(".png"))
    assert n_tex_packed >= n_textured, f"usdz에 텍스처 누락: {n_tex_packed}/{n_textured}"

    stage_check = Usd.Stage.Open(str(usdz_path))
    assert stage_check, "생성된 usdz를 다시 열 수 없음"

    size_mb = usdz_path.stat().st_size / 1e6
    log(f"완료: {usdz_path} ({size_mb:.1f}MB, 내부 파일 {len(names)}개)")
    log("아이폰으로 옮겨 QuickLook(파일 앱에서 열기)으로 판정")


if __name__ == "__main__":
    main()
