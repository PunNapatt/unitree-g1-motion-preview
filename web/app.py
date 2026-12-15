"""Local web interface and single-worker queue for G1 video previews."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
import shutil
from pathlib import Path
import subprocess
import sys
from threading import Lock
from time import monotonic
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from preview import MAX_BYTES

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PREVIEW_DATA", str(ROOT.parent / "data"))).resolve()
DATA.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="G1 Motion Preview")
worker = ThreadPoolExecutor(max_workers=1)
lock = Lock()
jobs: dict[str, dict] = {}


class PreviewName(BaseModel):
    name: str = Field(min_length=1, max_length=120)


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def existing_preview(directory: Path) -> dict:
    """Read a saved result, including clips produced before names were supported."""
    result = directory / "result.json"
    if result.is_file():
        return json.loads(result.read_text())
    if (directory / "preview.mp4").is_file():
        return {"status": "done"}
    if any((directory / filename).exists() for filename in ("render.log", "motion.npz", "motion.csv")):
        return {"status": "failed", "error": "Generation was interrupted. Upload the motion again to retry."}
    return {}


def display_metadata(directory: Path) -> dict:
    metadata = directory / "preview.json"
    if metadata.is_file():
        return json.loads(metadata.read_text())
    return {"name": "Preview " + directory.name[:8],
            "created_at": datetime.fromtimestamp(directory.stat().st_mtime, timezone.utc).isoformat()}


def log_event(directory: Path, message: str) -> None:
    with (directory / "render.log").open("a") as stream:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        stream.write(f"{stamp} {message}\n")


def run_preview(job_id: str, source: Path, csv_fps: float, csv_quaternion: str) -> None:
    output = source.with_name("partial.mp4")
    started = monotonic()
    progress = output.with_name("progress.json")
    with lock:
        jobs[job_id].update(status="running", started=started)
    try:
        backend = os.environ.get("MUJOCO_GL", "egl")
        for current in ("egl", "osmesa") if backend == "egl" else (backend,):
            output.unlink(missing_ok=True)
            progress.unlink(missing_ok=True)
            env = dict(os.environ, MUJOCO_GL=current, LIBGL_ALWAYS_SOFTWARE="1")
            mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
            if current == "egl" and mesa.is_file():
                env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(mesa))
            log_event(source.parent, f"Starting validation and render with {current.upper()}.")
            result = subprocess.run([sys.executable, str(ROOT / "preview.py"), str(source), str(output),
                                     str(csv_fps), csv_quaternion],
                                    env=env, capture_output=True, text=True, timeout=300)
            if result.stderr.strip():
                log_event(source.parent, result.stderr.strip())
            if result.returncode in (0, 2):
                break
            logging.warning("Preview %s failed with %s: %s", job_id, current, result.stderr)
            log_event(source.parent, f"{current.upper()} exited with code {result.returncode}.")
        if result.returncode == 2:
            raise ValueError(result.stderr.strip())
        if result.returncode:
            raise RuntimeError(f"Headless rendering failed. Diagnostic log: data/{job_id}/render.log")
        metadata = json.loads(result.stdout.strip().splitlines()[-1])
        output.rename(source.with_name("preview.mp4"))
        finished = dict(status="done", elapsed_s=monotonic() - started, **metadata)
        log_event(source.parent, f"MP4 ready in {finished['elapsed_s']:.1f} s.")
        outcome = finished
    except Exception as exc:
        message = "Rendering exceeded the five-minute limit." if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
        failed = dict(status="failed", error=message, elapsed_s=monotonic() - started)
        logging.warning("Preview %s failed: %s", job_id, message)
        outcome = failed
        log_event(source.parent, f"Failed: {message}")
    finally:
        source.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
        progress.unlink(missing_ok=True)
        progress.with_suffix(".tmp").unlink(missing_ok=True)
    with lock:
        try:
            write_json(source.with_name("result.json"), outcome)
        finally:
            jobs[job_id].update(outcome)


@app.get("/")
def homepage():
    return FileResponse(ROOT / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/previews", status_code=202)
def submit(file: UploadFile = File(...), csv_fps: Annotated[float, Form()] = 50,
           csv_quaternion: Annotated[str, Form()] = "xyzw", name: Annotated[str, Form(max_length=120)] = ""):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".npz", ".csv"}:
        raise HTTPException(415, "Upload a G1 reference motion in .npz or .csv format")
    if suffix == ".csv" and (not 1 <= csv_fps <= 240 or csv_quaternion not in {"xyzw", "wxyz"}):
        raise HTTPException(422, "CSV requires FPS between 1 and 240 and quaternion order xyzw or wxyz")
    with lock:
        if sum(job["status"] in {"queued", "running"} for job in jobs.values()) >= 5:
            raise HTTPException(429, "Preview queue is full. Try again after a job finishes.")
        job_id = uuid4().hex
        jobs[job_id] = {"status": "queued"}
    directory = DATA / job_id
    source = directory / ("motion" + suffix)
    try:
        directory.mkdir()
        display_name = name.strip() or Path(file.filename or "").stem[:120] or "Untitled preview"
        write_json(directory / "preview.json", {"name": display_name,
                   "created_at": datetime.now(timezone.utc).isoformat()})
        with source.open("xb") as target:
            size = 0
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Upload exceeds 16 MiB")
                target.write(chunk)
            if size == 0:
                raise HTTPException(422, "Upload is empty")
        log_event(directory, f"Upload received ({size:,} bytes). Waiting for a worker.")
        if suffix == ".csv":
            log_event(directory, f"CSV settings: {csv_fps:g} FPS, root quaternion {csv_quaternion}.")
        worker.submit(run_preview, job_id, source, csv_fps, csv_quaternion)
    except Exception:
        with lock:
            jobs.pop(job_id)
        source.unlink(missing_ok=True)
        (directory / "render.log").unlink(missing_ok=True)
        (directory / "preview.json").unlink(missing_ok=True)
        (directory / "preview.tmp").unlink(missing_ok=True)
        if directory.is_dir():
            directory.rmdir()
        raise
    return {"id": job_id, "status": "queued"}


@app.get("/api/previews")
def history():
    with lock:
        previews = []
        for directory in DATA.iterdir():
            if not directory.is_dir() or directory.is_symlink():
                continue
            try:
                if UUID(directory.name).hex != directory.name:
                    continue
            except ValueError:
                continue
            record = jobs.get(directory.name) or existing_preview(directory)
            if record:
                previews.append(dict(display_metadata(directory), id=directory.name, status=record["status"]))
    return sorted(previews, key=lambda preview: preview["created_at"], reverse=True)


@app.patch("/api/previews/{job_id}")
def rename(job_id: UUID, body: PreviewName):
    directory = DATA / job_id.hex
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "Enter a preview name")
    with lock:
        if directory.is_symlink() or not directory.is_dir() or not (
                jobs.get(job_id.hex) or existing_preview(directory)):
            raise HTTPException(404, "Preview not found")
        metadata = dict(display_metadata(directory), name=name)
        write_json(directory / "preview.json", metadata)
    return metadata


@app.delete("/api/previews/{job_id}", status_code=204)
def delete(job_id: UUID):
    directory = DATA / job_id.hex
    with lock:
        current = jobs.get(job_id.hex, {})
        if current.get("status") in {"queued", "running"}:
            raise HTTPException(409, "Wait for the preview to finish before deleting")
        if directory.is_symlink() or not directory.is_dir() or not (current or existing_preview(directory)):
            raise HTTPException(404, "Preview not found")
        shutil.rmtree(directory)
        jobs.pop(job_id.hex, None)
    return Response(status_code=204)


@app.get("/api/previews/{job_id}")
def status(job_id: UUID):
    identifier = job_id.hex
    directory = DATA / identifier
    with lock:
        job = dict(jobs.get(identifier) or existing_preview(directory))
        if job:
            job.update(display_metadata(directory))
            started = job.pop("started", None)
            if job["status"] == "running":
                job["elapsed_s"] = monotonic() - started
                try:
                    job.update(json.loads((directory / "progress.json").read_text()))
                except FileNotFoundError:
                    pass
            log = directory / "render.log"
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 8192))
                    job["log"] = stream.read().decode(errors="replace")
            return job
    raise HTTPException(404, "Preview not found")


@app.get("/api/previews/{job_id}/video")
def video(job_id: UUID):
    path = DATA / job_id.hex / "preview.mp4"
    if not path.is_file():
        raise HTTPException(404, "Video is not ready")
    return FileResponse(path, media_type="video/mp4")
