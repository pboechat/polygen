import json
import logging
import os

import httpx

API_BASE = os.getenv("POLYGEN_API_BASE", "http://localhost:9000/v1")
# OpenAI-compatible (0 = no limit)
MAX_TOKENS = int(os.getenv("POLYGEN_MAX_TOKENS", "0"))
# llama.cpp-specific (optional)
N_PREDICT = int(os.getenv("POLYGEN_N_PREDICT", "0"))

SYSTEM_PROMPT = """You are a 3D model generation assistant.

Return ONLY compact JSON (no backticks, no comments, no markdown) describing a single low-poly mesh.

Requirements:
1. Top-level JSON object with keys: vertices, faces, uvs, materials (do NOT output normals or tangents; they are derived).
2. vertices: array of [x,y,z] float triplets. Use right-handed coordinates (Y up, Z forward).
3. faces: array of [i0,i1,i2] integer triplets (ONLY triangles). Each index references vertices (0-based).
4. Winding: counter-clockwise (CCW) when looking at the outside of the surface.
5. No degenerate faces (all three indices distinct, non-collinear area > 0).
6. Index bounds: 0 <= i < len(vertices) for every face index.
7. Avoid duplicate vertices; reuse indices where possible. If seams/sharp edges are needed, duplicate vertices intentionally.
8. materials: array; at least one entry {"name": string, "color": [r,g,b,a]} with 0.0–1.0 floats.
9. uvs are REQUIRED and must be PER-VERTEX (NOT per-face):
     - uvs: array of [u,v] float pairs in [0,1].
     - CRITICAL: len(uvs) MUST EQUAL len(vertices). One uv pair for each vertex, in the SAME ORDER as vertices.
     - If you duplicate a vertex for a seam, also add the corresponding uv for that duplicated vertex so lengths still match.
     - Do NOT output more or fewer uv entries than vertices. Do NOT output per-face or per-index uv arrays.
10. Scale: keep the largest dimension roughly within [-1, 1].
11. No extra keys. No trailing commas. Strict JSON only.
12. Before returning, double-check: len(uvs) == len(vertices). If not, fix by adding/removing uv entries to match vertices exactly (prefer duplicating the appropriate uv when vertices were duplicated for seams).

Schema Example (illustrative, do not repeat):
{
    "vertices": [[0.0,0.0,0.0],[1.0,0.0,0.0],[0.0,1.0,0.0]],
    "faces": [[0,1,2]],
    "uvs": [[0.0,0.0],[1.0,0.0],[0.0,1.0]],
    "materials": [{"name":"default","color":[0.8,0.8,0.8,1.0]}]
}

Output ONLY the JSON object. No explanations, no normals, no tangents, no additional fields.
"""


log = logging.getLogger("polygen.llm")


def query_llm(prompt: str, timeout: float = 300, force_stream: bool = False) -> dict:
    """Query the local LLM server and return parsed JSON instructions.

    Parameters
    ----------
    prompt: str
        User text prompt describing the 3D object.
    timeout: float
        Request timeout in seconds (default 300). Overridden via CLI.
    """
    headers = {"Content-Type": "application/json"}
    base_payload = {
        "model": "ignored",  # not used by local server
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }

    if MAX_TOKENS > 0:
        base_payload["max_tokens"] = MAX_TOKENS  # OpenAI-compatible

    if N_PREDICT > 0:
        base_payload["n_predict"] = N_PREDICT  # llama.cpp hint

    url = f"{API_BASE}/chat/completions"

    # First attempt: enforce JSON output format if supported
    payload = dict(base_payload)
    payload["response_format"] = {"type": "json_object"}
    if not force_stream:
        try:
            resp = httpx.post(url, headers=headers,
                              json=payload, timeout=timeout)
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            log.debug("response_format not accepted (%s). Retrying without.", e)
            payload = dict(base_payload)
            resp = httpx.post(url, headers=headers,
                              json=payload, timeout=timeout)
            resp.raise_for_status()

        j = resp.json()
        choice0 = (j.get("choices") or [{}])[0]
        finish_reason = choice0.get("finish_reason")
        if finish_reason:
            log.debug("finish_reason (non-stream): %s", finish_reason)
        content = choice0.get("message", {}).get("content") or \
            choice0.get("text") or ""
        log.debug("HTTP content-length: %s",
                  resp.headers.get("content-length"))
        log.debug("Raw LLM response: %s", content)

        # Try direct parse
        try:
            data = json.loads(content)
            log.debug(
                "Parsed instructions sizes: vertices=%s faces=%s uvs=%s materials=%s",
                len(data.get("vertices", [])),
                len(data.get("faces", [])),
                len(data.get("uvs", [])),
                len(data.get("materials", [])),
            )
            return data
        except json.JSONDecodeError:
            log.warning(
                "Primary parse failed (possibly truncated). Trying streaming fallback...")
    else:
        log.debug(
            "force_stream enabled; skipping non-stream request and using streaming path")

    # Streaming path: accumulate delta content
    stream_payload = dict(base_payload)
    stream_payload["stream"] = True
    # Prefer response_format in stream too, but some servers don't allow it
    stream_payload["response_format"] = {"type": "json_object"}

    def stream_once(p: dict) -> str | None:
        acc: list[str] = []
        try:
            with httpx.stream("POST", url, headers=headers, json=p, timeout=timeout) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    if isinstance(line, bytes):
                        line = line.decode("utf-8", errors="ignore")
                    # Support both SSE (data: ...) and raw JSON lines
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                    elif line.startswith("event:"):
                        # ignore event headers
                        continue
                    else:
                        data_str = line.strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        ev = json.loads(data_str)
                    except Exception:
                        continue
                    choice = (ev.get("choices") or [{}])[0]
                    # Try multiple locations for streamed text
                    delta = (choice.get("delta") or {}).get("content")
                    if delta is None:
                        delta = choice.get("text")
                    if delta is None:
                        delta = (choice.get("message") or {}).get("content")
                    fr = choice.get("finish_reason") or ev.get("finish_reason")
                    if fr:
                        log.debug("finish_reason (stream): %s", fr)
                    if delta:
                        acc.append(delta)
        except Exception as e2:
            log.debug("stream_once failed: %s", e2)
            return None
        return "".join(acc) if acc else None

    content2 = stream_once(stream_payload)
    if not content2:
        # retry without response_format
        stream_payload.pop("response_format", None)
        content2 = stream_once(stream_payload)

    if content2:
        log.debug("Stream-accumulated content: %s",
                  content2)
        try:
            data = json.loads(content2)
            return data
        except json.JSONDecodeError:
            log.error("Failed to parse JSON after streaming fallback")

    raise ValueError("LLM did not return valid JSON")
