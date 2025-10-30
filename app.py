import os
import io
import uuid
import zipfile
import threading
import requests
from pathlib import Path
from typing import Optional, Dict, Union

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel, HttpUrl
import replicate

# Mesh conversion
import trimesh

# --- Optional import for explicit type check (Replicate file outputs)
try:
    from replicate.helpers import FileOutput
except Exception:
    FileOutput = tuple()  # harmless sentinel

# =======================
# CONFIG
# =======================
REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN")
if not REPLICATE_API_TOKEN:
    raise RuntimeError("Set REPLICATE_API_TOKEN env var first.")

# Pin a known working multiview version
MODEL_2MV = os.getenv(
    "MULTIVIEW_MODEL",
    "tencent/hunyuan3d-2mv:71798fbc3c9f7b7097e3bb85496e5a797d8b8f616b550692e7c3e176a8e9e5db",
)

SINGLEVIEW_MODEL = os.getenv("SINGLEVIEW_MODEL", "tencent/hunyuan3d-2:b1b9449a1277e10402781c5d41eb30c0a0683504fb23fab591ca9dfc2aabe1cb")


BASE_DIR = Path(__file__).resolve().parent
PUBLIC = BASE_DIR / "public"
UPLOADS = BASE_DIR / "uploads"
PUBLIC.mkdir(exist_ok=True)
UPLOADS.mkdir(exist_ok=True)

app = FastAPI(title="Hunyuan3D-2MV Async REST API (URLs + Uploads → GLB with textures)")
app.mount("/public", StaticFiles(directory=PUBLIC), name="public")

# Simple in-memory job store
jobs: Dict[str, dict] = {}

# =======================
# SCHEMAS
# =======================
class MultiViewInput(BaseModel):
    front_image: Optional[HttpUrl] = None
    left_image: Optional[HttpUrl] = None
    back_image: Optional[HttpUrl] = None

# We'll normalize all jobs to this internal payload:
#   {"front": <URL or local path>, "left": <...>, "back": <...>}
JobInputs = Dict[str, str]  # keys in {"front","left","back"}; values are URL or local path


# =======================
# HELPERS
# =======================
def _http_bytes(url: str, timeout: int = 300) -> bytes:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content

def _bytes_and_url_from_replicate_output(output):
    """
    Normalize Replicate outputs to (bytes, url_or_none).
    Handles:
      - replicate.helpers.FileOutput
      - plain URL string
      - list/dict containing URLs or FileOutput
      - raw bytes/bytearray
    """
    # A) Explicit FileOutput
    if FileOutput and isinstance(output, FileOutput):
        origin_url = getattr(output, "url", None)
        read_attr = getattr(output, "read", None)
        if callable(read_attr):
            return read_attr(), origin_url
        path_attr = getattr(output, "path", None)
        if path_attr:
            p = path_attr() if callable(path_attr) else path_attr
            return Path(p).read_bytes(), origin_url
        if isinstance(origin_url, str) and origin_url.startswith("http"):
            return _http_bytes(origin_url), origin_url
        raise RuntimeError("FileOutput had no read(), path, or url.")

    # B) Objects that quack like FileOutput
    url_attr = getattr(output, "url", None)
    read_attr = getattr(output, "read", None)
    path_attr = getattr(output, "path", None)
    if url_attr is not None or read_attr is not None or path_attr is not None:
        origin_url = url_attr() if callable(url_attr) else url_attr
        if callable(read_attr):
            return read_attr(), origin_url
        if path_attr:
            p = path_attr() if callable(path_attr) else path_attr
            return Path(p).read_bytes(), origin_url
        if isinstance(origin_url, str) and origin_url.startswith("http"):
            return _http_bytes(origin_url), origin_url

    # C) Plain URL string
    if isinstance(output, str) and output.startswith("http"):
        return _http_bytes(output), output

    # D) List -> recurse first element
    if isinstance(output, list) and output:
        return _bytes_and_url_from_replicate_output(output[0])

    # E) Dict -> try URL-ish values first, then recurse
    if isinstance(output, dict):
        for v in output.values():
            if isinstance(v, str) and v.startswith("http"):
                return _http_bytes(v), v
        for v in output.values():
            try:
                return _bytes_and_url_from_replicate_output(v)
            except Exception:
                continue

    # F) Raw bytes
    if isinstance(output, (bytes, bytearray)):
        return bytes(output), None

    raise RuntimeError(f"Unexpected Replicate output type: {type(output)}")

def _get_public_base_url() -> str:
    try:
        ip = requests.get("https://api.ipify.org", timeout=3).text
        # Port is 8080 because uvicorn is exposed on 8080 in Dockerfile
        return f"http://{ip}:8080"
    except Exception:
        return "http://127.0.0.1:8080"

def _save_uploaded_file(job_id: str, f: UploadFile, role: str) -> str:
    """
    Save an uploaded image into /uploads/<job_id>/<role>.<ext> and return path.
    role in {"front","left","back"}.
    """
    job_dir = UPLOADS / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    # try to preserve extension
    ext = ".png"
    if f.filename and "." in f.filename:
        ext = "." + f.filename.split(".")[-1].lower()
    out_path = job_dir / f"{role}{ext}"
    with open(out_path, "wb") as w:
        w.write(f.file.read())
    return str(out_path.resolve())

def _extract_zip_to_public_subdir(zip_bytes: bytes, job_id: str) -> Path:
    """
    Extracts a ZIP to /public/<job_id>/ and returns that directory Path.
    """
    out_dir = PUBLIC / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        zf.extractall(out_dir)
    return out_dir

def _find_mesh_candidate(folder: Path) -> Optional[Path]:
    """
    Returns the best candidate mesh file inside 'folder'.
    Priority: .glb > .gltf > .obj > .ply
    """
    for ext in (".glb", ".gltf", ".obj", ".ply"):
        files = list(folder.rglob(f"*{ext}"))
        if files:
            return files[0]
    return None

def _to_single_glb_with_textures(src_folder: Path, out_glb_path: Path) -> None:
    """
    Convert meshes in 'src_folder' to a single GLB with embedded textures using trimesh.
    - If a GLB is already present, copy it directly.
    - If OBJ/MTL+textures present, load and export GLB (textures embedded).
    """
    # 1) If a GLB already exists, just copy the first one
    glbs = list(src_folder.rglob("*.glb"))
    if glbs:
        out_glb_path.write_bytes(glbs[0].read_bytes())
        return

    # 2) Otherwise, pick best mesh candidate and convert to GLB
    candidate = _find_mesh_candidate(src_folder)
    if candidate is None:
        raise RuntimeError("No mesh file found to convert to GLB.")

    # Load with trimesh; it can return a Trimesh or a Scene
    loaded = trimesh.load(candidate, force="mesh", process=False)

    # Build scene for export; this helps keep materials/textures
    if isinstance(loaded, trimesh.Trimesh):
        scene = loaded.scene()
    elif isinstance(loaded, trimesh.Scene):
        scene = loaded
    else:
        # e.g., PathSequence; try to make a scene
        scene = trimesh.Scene(loaded)

    # Export GLB (binary glTF). Trimesh will pack textures if it can resolve them.
    glb_bytes = trimesh.exchange.gltf.export_glb(scene)
    out_glb_path.write_bytes(glb_bytes)

def _build_replicate_inputs(job_inputs: JobInputs):
    """
    Convert internal job inputs to replicate.run inputs.
    If value looks like local path -> open as binary file.
    If value looks like URL -> pass the string.
    """
    out: Dict[str, Union[str, io.BufferedReader]] = {}
    for role_key, replica_key in (("front", "front_image"), ("left", "left_image"), ("back", "back_image")):
        v = job_inputs.get(role_key)
        if not v:
            continue
        if v.startswith("http://") or v.startswith("https://"):
            out[replica_key] = v
        else:
            out[replica_key] = open(v, "rb")
    return out


# =======================
# BACKGROUND TASK
# =======================
def process_job(job_id: str, job_inputs: JobInputs):
    try:
        inputs = _build_replicate_inputs(job_inputs)

        # Run Hunyuan3D-2MV
        output = replicate.run(MODEL_2MV, input=inputs)
        data, origin_url = _bytes_and_url_from_replicate_output(output)

        # --- If it's a ZIP (OBJ/MTL/PNG or GLB inside), extract + convert to a single GLB
        if len(data) >= 4 and data[:4] == b"PK\x03\x04":
            extract_dir = _extract_zip_to_public_subdir(data, job_id)
            final_glb_path = PUBLIC / f"{job_id}.glb"
            _to_single_glb_with_textures(extract_dir, final_glb_path)

            jobs[job_id]["status"] = "completed"
            jobs[job_id]["download_url"] = f"{_get_public_base_url()}/public/{final_glb_path.name}"
            jobs[job_id]["origin_url"] = origin_url
            jobs[job_id]["format"] = "glb (textured)"
            return

        # --- Otherwise, assume GLB bytes already (textures embedded)
        out_name = f"{job_id}.glb"
        out_path = PUBLIC / out_name
        out_path.write_bytes(data)

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["download_url"] = f"{_get_public_base_url()}/public/{out_name}"
        jobs[job_id]["origin_url"] = origin_url
        jobs[job_id]["format"] = "glb (textured)"

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)


# =======================
# ENDPOINTS
# =======================
@app.post("/mv")
def generate_multiview_async(payload: MultiViewInput):
    # Normalize to internal job inputs (URLs)
    job_inputs: JobInputs = {}
    if payload.front_image:
        job_inputs["front"] = str(payload.front_image)
    if payload.left_image:
        job_inputs["left"] = str(payload.left_image)
    if payload.back_image:
        job_inputs["back"] = str(payload.back_image)
    if not job_inputs:
        raise HTTPException(status_code=400, detail="Provide at least one of: front_image, left_image, back_image.")

    job_id = uuid.uuid4().hex
    jobs[job_id] = {
        "status": "processing",
        "start_time": job_id,  # simple marker
        "inputs": job_inputs,
    }

    threading.Thread(target=process_job, args=(job_id, job_inputs), daemon=True).start()

    return {
        "acknowledged": True,
        "job_id": job_id,
        "status_check_url": f"{_get_public_base_url()}/status?job_id={job_id}",
    }


@app.post("/mv_uploads")
async def generate_multiview_uploads_async(
    # You can provide any subset; at least one required
    front_image: Optional[UploadFile] = File(None),
    left_image: Optional[UploadFile] = File(None),
    back_image: Optional[UploadFile] = File(None),
):
    if not any([front_image, left_image, back_image]):
        raise HTTPException(status_code=400, detail="Upload at least one of: front_image, left_image, back_image")

    job_id = uuid.uuid4().hex
    job_inputs: JobInputs = {}

    # Save provided files to /uploads/<job_id> and reference local paths
    if front_image:
        job_inputs["front"] = _save_uploaded_file(job_id, front_image, "front")
    if left_image:
        job_inputs["left"] = _save_uploaded_file(job_id, left_image, "left")
    if back_image:
        job_inputs["back"] = _save_uploaded_file(job_id, back_image, "back")

    jobs[job_id] = {
        "status": "processing",
        "start_time": job_id,
        "inputs": job_inputs,
    }

    threading.Thread(target=process_job, args=(job_id, job_inputs), daemon=True).start()

    return {
        "acknowledged": True,
        "job_id": job_id,
        "status_check_url": f"{_get_public_base_url()}/status?job_id={job_id}",
    }


@app.get("/status")
def check_status(job_id: str = Query(...)):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"status": "unknown job_id"})
    return job


class PaintTextureUrlIn(BaseModel):
    mesh_url: HttpUrl          # geometry-only mesh (.obj or .glb)
    image_url: HttpUrl         # first/front reference image

def _save_url(url: str, out_path: Path):
    r = requests.get(url, timeout=300); r.raise_for_status()
    out_path.write_bytes(r.content)

def _save_mesh_from_url(job_id: str, mesh_url: str) -> Path:
    job_dir = UPLOADS / job_id; job_dir.mkdir(parents=True, exist_ok=True)
    ext = ".glb" if mesh_url.lower().endswith(".glb") else (".obj" if mesh_url.lower().endswith(".obj") else ".glb")
    out = job_dir / f"target{ext}"
    _save_url(mesh_url, out)
    return out

def _save_image_from_url(job_id: str, image_url: str) -> Path:
    job_dir = UPLOADS / job_id; job_dir.mkdir(parents=True, exist_ok=True)
    out = job_dir / "front.png"
    _save_url(image_url, out)
    return out

def _ensure_local_textured_from_singleview(job_id: str, image_path: Path) -> Path:
    """Run Hunyuan single-view textured on the image and return local textured mesh path (.glb or extracted)."""
    # Call replicate
    output = replicate.run(SINGLEVIEW_MODEL, input={"image": open(image_path, "rb")})
    data, origin_url = _bytes_and_url_from_replicate_output(output)

    # Save as file(s)
    tmp = UPLOADS / job_id / "singleview_out"
    tmp.mkdir(parents=True, exist_ok=True)
    # If ZIP, extract; else write as glb
    if len(data) >= 4 and data[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extractall(tmp)
        # prefer a GLB if present
        glbs = list(tmp.rglob("*.glb"))
        if glbs:
            return glbs[0]
        # otherwise return an OBJ
        objs = list(tmp.rglob("*.obj"))
        if objs:
            return objs[0]
        raise RuntimeError("Single-view returned ZIP without a mesh.")
    else:
        glb = tmp / "sv_textured.glb"
        glb.write_bytes(data)
        return glb

def _blender_bake(source_mesh: Path, target_mesh: Path, out_glb: Path, img_size=2048):
    script = (Path(__file__).parent / "blender_bake.py").resolve()
    if not script.exists():
        raise RuntimeError("blender_bake.py not found next to app.py")
    import subprocess, shlex
    cmd = f"blender -b -P {script} -- --source_mesh {source_mesh} --target_mesh {target_mesh} --out_glb {out_glb} --img_size {img_size}"
    res = subprocess.run(shlex.split(cmd), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Blender bake failed\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

def process_job_paint(job_id: str, mesh_path: Path, image_path: Path):
    try:
        jobs[job_id]["stage"] = "singleview_texture"
        src_textured = _ensure_local_textured_from_singleview(job_id, image_path)   # GLB or OBJ textured

        jobs[job_id]["stage"] = "bake_transfer"
        final_glb = PUBLIC / f"{job_id}.glb"
        _blender_bake(source_mesh=src_textured, target_mesh=mesh_path, out_glb=final_glb, img_size=2048)

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["format"] = "glb (textured)"
        jobs[job_id]["download_url"] = f"{_get_public_base_url()}/public/{final_glb.name}"
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)

@app.post("/paint_texture")
def paint_texture_urls(payload: PaintTextureUrlIn):
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"status": "processing", "stage": "init"}

    mesh_path = _save_mesh_from_url(job_id, str(payload.mesh_url))
    image_path = _save_image_from_url(job_id, str(payload.image_url))

    threading.Thread(target=process_job_paint, args=(job_id, mesh_path, image_path), daemon=True).start()
    return {
        "acknowledged": True,
        "job_id": job_id,
        "status_check_url": f"{_get_public_base_url()}/status?job_id={job_id}",
    }

# (Optional uploads variant)
@app.post("/paint_texture_uploads")
async def paint_texture_uploads(mesh_file: UploadFile = File(...), image: UploadFile = File(...)):
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"status": "processing", "stage": "init"}

    # save mesh
    mesh_ext = ".glb"
    if mesh_file.filename and "." in mesh_file.filename:
        mesh_ext = "." + mesh_file.filename.split(".")[-1].lower()
    mesh_path = UPLOADS / job_id / f"target{mesh_ext}"
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    mesh_path.write_bytes(mesh_file.file.read())

    # save image
    img_path = UPLOADS / job_id / "front.png"
    img_path.write_bytes(image.file.read())

    threading.Thread(target=process_job_paint, args=(job_id, mesh_path, img_path), daemon=True).start()
    return {
        "acknowledged": True,
        "job_id": job_id,
        "status_check_url": f"{_get_public_base_url()}/status?job_id={job_id}",
    }