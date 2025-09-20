import argparse
import asyncio
import logging
import os
import re
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from polygen.llm_client import query_llm
from polygen.model_builder import build_model
from polygen.validation import (InstructionValidationError,
                                normalize_instructions, validate_instructions)

log = logging.getLogger("polygen.webapp")


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


app = FastAPI(title="polygen",
              description="Generate 3D models from text prompts")

# Will be set / configured at startup based on CLI args
OUTPUT_DIR: Optional[Path] = None
# if set, enforce cap by deleting oldest files
MAX_OUTPUT_SIZE_BYTES: Optional[int] = None
CLEANUP_INTERVAL: int = 300  # seconds
_LAST_CLEANUP_LOG: float = 0.0

# Mount static assets
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Permissive CORS for convenience (can be restricted later)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

index_path = STATIC_DIR / "index.html"


@app.get("/", response_class=HTMLResponse)
async def index():  # noqa: D401
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>polygen</h1><p>index.html missing.</p>", status_code=500)


@app.post("/generate")
async def generate(
    prompt: str = Form(...),
    format_gltf: Optional[bool] = Form(False),
    format_glb: Optional[bool] = Form(False),
    format_obj: Optional[bool] = Form(False),
    tangents: Optional[bool] = Form(False),
    timeout: int = Form(600),
):
    """Generate a model file and return it for download.

    The UI exposes three checkboxes for format selection. If multiple are selected,
    the first in priority order (glb, gltf, obj) is used.
    """
    # Determine output extension
    ext_priority = []
    if format_glb:
        ext_priority.append(".glb")
    if format_gltf:
        ext_priority.append(".gltf")
    if format_obj:
        ext_priority.append(".obj")
    if not ext_priority:
        # Default to gltf
        ext_priority = [".gltf"]
    ext = ext_priority[0]

    model_id = uuid.uuid4().hex[:8]
    filename = f"polygen_{model_id}{ext}"
    if OUTPUT_DIR is not None:
        # Ensure directory exists (should already, but double-check)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUTPUT_DIR / filename
    else:
        tmpdir = Path(tempfile.mkdtemp(prefix="polygen_"))
        out_path = tmpdir / filename

    log.info("Generating model (ext=%s) for prompt: %s", ext, prompt)
    try:
        instructions = await asyncio.get_event_loop().run_in_executor(
            None, lambda: query_llm(prompt, timeout=timeout)
        )
        instructions = normalize_instructions(instructions)
        validate_instructions(instructions)
        await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: build_model(
                instructions, str(out_path), generate_tangents=bool(tangents)
            ),
        )
    except InstructionValidationError as ve:
        log.error("Validation failed: %s", ve)
        return JSONResponse(status_code=400, content={"error": str(ve)})
    except Exception as e:  # broad catch to return JSON error
        log.exception("Generation failed")
        return JSONResponse(status_code=500, content={"error": str(e)})

    # If the chosen format is OBJ or GLTF, bundle auxiliary files (MTL / BIN) into a zip.
    if ext in (".obj", ".gltf"):
        related_files = []
        base = out_path.with_suffix("")
        if ext == ".obj":
            mtl_path = base.with_suffix(".mtl")
            if mtl_path.exists():
                related_files.append(mtl_path)
        elif ext == ".gltf":
            # External buffer file usually shares base name with .bin extension
            bin_path = base.with_suffix(".bin")
            if bin_path.exists():
                related_files.append(bin_path)
        # If we have auxiliary files, zip them together with the primary file
        if related_files:
            zip_name = f"{base.name}.zip"
            if OUTPUT_DIR is not None:
                zip_path = OUTPUT_DIR / zip_name
            else:
                zip_path = out_path.parent / zip_name
            with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(out_path, arcname=out_path.name)
                for rf in related_files:
                    zf.write(rf, arcname=rf.name)
            log.info("Bundled assets into zip: %s (files: %s)", zip_path, [
                     out_path.name] + [p.name for p in related_files])
            return FileResponse(path=zip_path, filename=zip_name, media_type="application/zip")

    media_type = "model/gltf+json"
    if ext == ".glb":
        media_type = "model/gltf-binary"
    elif ext == ".obj":
        media_type = "text/plain"  # bare OBJ without companion files

    return FileResponse(path=out_path, filename=filename, media_type=media_type)


def _configure_logging():
    logging.basicConfig(level=os.getenv("POLYGEN_LOG", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")


SIZE_RE = re.compile(r"^(?P<num>\d+)(?P<unit>[KMGTP]?B?)$", re.IGNORECASE)


def _parse_size(size_str: str) -> int:
    """Parse human friendly size strings like '500M', '2G', '1500K'.

    Supports units: K, M, G, T, P (optionally suffixed with 'B'). No unit -> bytes.
    Raises ValueError on malformed input.
    """
    s = size_str.strip()
    m = SIZE_RE.match(s)
    if not m:
        raise ValueError(f"Invalid size specifier: {size_str}")
    num = int(m.group('num'))
    unit = m.group('unit').upper()
    mul = 1
    if unit.startswith('K'):
        mul = 1024
    elif unit.startswith('M'):
        mul = 1024 ** 2
    elif unit.startswith('G'):
        mul = 1024 ** 3
    elif unit.startswith('T'):
        mul = 1024 ** 4
    elif unit.startswith('P'):
        mul = 1024 ** 5
    return num * mul


def _run_cleanup():
    """Enforce size cap by deleting oldest files until under limit.

    Only runs if OUTPUT_DIR and MAX_OUTPUT_SIZE_BYTES are set.
    """
    global _LAST_CLEANUP_LOG
    if OUTPUT_DIR is None or MAX_OUTPUT_SIZE_BYTES is None:
        return
    try:
        if not OUTPUT_DIR.exists():  # nothing to do
            return
        files = [p for p in OUTPUT_DIR.iterdir() if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        if total <= MAX_OUTPUT_SIZE_BYTES:
            return
        # Sort oldest first by mtime
        files.sort(key=lambda p: p.stat().st_mtime)
        for f in files:
            if total <= MAX_OUTPUT_SIZE_BYTES:
                break
            try:
                size = f.stat().st_size
                f.unlink()
                total -= size
                log.info(
                    "Cleanup removed %s (freed %d bytes, new total %d bytes)", f.name, size, total)
            except Exception:  # pragma: no cover
                log.warning("Failed to delete %s during cleanup",
                            f, exc_info=True)
        now = time.time()
        if now - _LAST_CLEANUP_LOG > 60:  # rate-limit summary log
            _LAST_CLEANUP_LOG = now
            log.info("Post-cleanup total size: %d bytes (limit %d)",
                     total, MAX_OUTPUT_SIZE_BYTES)
    except Exception:  # pragma: no cover
        log.exception("Unexpected error during cleanup")


async def _periodic_cleanup_task():  # pragma: no cover - background loop
    while True:
        await asyncio.sleep(CLEANUP_INTERVAL)
        _run_cleanup()


@app.on_event("startup")
async def _startup():  # pragma: no cover - side-effect
    # Kick off cleanup loop if configured
    if OUTPUT_DIR and MAX_OUTPUT_SIZE_BYTES:
        log.info("Starting periodic cleanup task: interval=%ss, max-size=%d bytes",
                 CLEANUP_INTERVAL, MAX_OUTPUT_SIZE_BYTES)
        asyncio.create_task(_periodic_cleanup_task())


def main():  # pragma: no cover - entrypoint
    """Start the FastAPI server via uvicorn.

    Accepts --host and --port arguments so user can run `python -m polygen.webapp --host 0.0.0.0 --port 8000`.
    """
    parser = argparse.ArgumentParser(description="polygen web interface")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Host interface (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port to bind (default 8000)")
    parser.add_argument("--reload", action="store_true",
                        help="Enable uvicorn reload (dev only)")
    parser.add_argument("-od", "--output-directory", dest="output_directory",
                        help="Directory to place generated model files (default: per-request temp dir). Will be created if missing.")
    parser.add_argument("--max-output-size", dest="max_output_size",
                        help="Maximum cumulative size of --output-directory before oldest files are deleted (e.g. 2G, 500M). Omit or 0 to disable cleanup.")
    parser.add_argument("--cleanup-interval", dest="cleanup_interval", type=int, default=300,
                        help="Seconds between cleanup scans (default: 300)")
    args = parser.parse_args()

    _configure_logging()
    import uvicorn  # local import so package still installable without optional dep at import time

    global OUTPUT_DIR, MAX_OUTPUT_SIZE_BYTES, CLEANUP_INTERVAL
    if args.output_directory:
        OUTPUT_DIR = Path(args.output_directory).expanduser().resolve()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        log.info("Using persistent output directory: %s", OUTPUT_DIR)
        if args.max_output_size and args.max_output_size.strip() not in ("0", "0B"):
            try:
                MAX_OUTPUT_SIZE_BYTES = _parse_size(args.max_output_size)
                if MAX_OUTPUT_SIZE_BYTES <= 0:
                    MAX_OUTPUT_SIZE_BYTES = None
                else:
                    log.info("Configured max output size: %s (%d bytes)",
                             args.max_output_size, MAX_OUTPUT_SIZE_BYTES)
            except ValueError as e:
                log.error("Failed to parse --max-output-size: %s", e)
        CLEANUP_INTERVAL = max(5, int(args.cleanup_interval))
    else:
        log.info("Using temporary per-request output directories")

    uvicorn.run(app, factory=True,
                host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":  # pragma: no cover
    main()
