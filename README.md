<img src="https://github.com/pboechat/polygen/blob/main/polygen/static/logo.png" alt="polygen" height="256px"></img>
===

`polygen` is a Python tool that generates **low‑poly 3D models** from **text descriptions** using a local LLM server (OpenAI-compatible API, e.g. `llama-server` from [`llama.cpp`](https://github.com/ggml-org/llama.cpp)).

## Features
- Command line: `polygen "a low-poly sword" -o sword.gltf`
- Web UI (FastAPI) with prompt form + download
- In-browser 3D preview (Three.js) for GLTF / GLB before downloading
- Connects to your local LLM server via HTTP (OpenAI-compatible)
- Structured JSON instructions (validated) → geometry buffers
- Export formats: `.gltf`, `.glb`, `.obj` (auto from output extension / checkbox)
- Optional tangent generation

## Install

```bash
pip install -e .
```

To also install optional dependencies for the web interface, use:

```bash
pip install -e .[web]
```

## CLI Usage

```bash
polygen "a low-poly sword" -o sword.glb --tangents
```

Environment variables:
- `POLYGEN_API_BASE` (default: http://localhost:9000/v1)
- `POLYGEN_MAX_TOKENS` (OpenAI style max tokens; 0 = server default)
- `POLYGEN_N_PREDICT` (llama.cpp hint; 0 = unset)

## Web Interface

Run the development server (requires `uvicorn` + `fastapi`):

```bash
polygen-webapp --host 0.0.0.0 --port 8000 \\
	-od ./generated_models \\
	--max-output-size 2G \\
	--cleanup-interval 300
```

Then open: http://localhost:8000

Features:
- Textarea for the prompt
- Checkboxes for output format (GLB / GLTF / OBJ). If multiple are selected, priority = GLB > GLTF > OBJ.
- Tangent generation option
- Automatic file download (filename pattern: `polygen_<id>.<ext>`)
 - Optional persistent output directory with automatic oldest-file cleanup when a size cap is set
 - 3D viewer: GLTF/GLB models are rendered with orbit controls before you choose to download

Or via script entry point (after install):

```bash
polygen-webapp --port 8000
```

### Webapp Extra CLI Arguments

| Arg | Description |
|-----|-------------|
| `-od, --output-directory PATH` | Persist generated models to PATH instead of temp dirs. |
| `--max-output-size SIZE` | When used with `-od`, cap cumulative size and delete oldest files until under limit. Examples: `500M`, `2G`, `750K`. Omit or set to `0` to disable. |
| `--cleanup-interval SECONDS` | Interval between background cleanup scans (default 300). Minimum enforced = 5 seconds. |

Size units are powers of two (1K = 1024 bytes, 1M = 1024^2, etc.).

### 3D Visualization Workflow

When you submit a prompt selecting GLTF or GLB output:
1. The model is generated server-side.
2. The binary/JSON is fetched but not immediately downloaded.
3. A Three.js viewer displays the geometry (auto-centered & framed, grid + lighting).
4. You can orbit (left-drag), zoom (wheel / middle-drag), pan (right-drag), double‑click to re-frame.
5. Use the "Auto-Rotate" toggle to spin the model slowly.
6. Press "Download" once satisfied. Archive formats (ZIP for OBJ+MTL or GLTF+BIN) skip preview.

If external CDNs are blocked, you can vendor Three.js locally (ask in an issue or follow inline comments in `static/app.js`).

## Programmatic Notes

Main modules:
- `polygen.app` – CLI entry point
- `polygen.webapp` – FastAPI factory (`create_app()`) and `main()` for uvicorn
- `polygen.llm_client.query_llm(prompt, timeout, force_stream)` – LLM call
- `polygen.model_builder.build_model(instructions, path)` – writes model
- `polygen.validation.validate_instructions(data)` – schema validation

## Roadmap Ideas
- Multiple material support output in GLTF
- Basic preview (three.js) in web UI
- Caching / deduplicate prompts
