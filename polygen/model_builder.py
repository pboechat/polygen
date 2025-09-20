import logging
import os
from typing import Any, Dict, Tuple

import numpy as np
from pygltflib import (GLTF2, Accessor, Asset, Buffer, BufferView, Mesh, Node,
                       Primitive, Scene)

# GL constants for BufferView.target (OpenGL enums)
# ARRAY_BUFFER and ELEMENT_ARRAY_BUFFER
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963


log = logging.getLogger("polygen.model_builder")


def _preprocess_mesh(instructions: Dict[str, Any], generate_tangents: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and preprocess raw instructions into unified mesh arrays.

    Returns (vertices, normals, uvs, indices, tangents?) flattened/typed for downstream builders.
    """
    raw_vertices = np.array(instructions["vertices"], dtype=np.float32)
    raw_faces = np.array(instructions["faces"], dtype=np.int64)
    # UVs now mandatory (1:1 with vertices before dedup). We still allow reuse in dedup stage.
    if "uvs" not in instructions:
        raise ValueError("uvs key is required in instructions")
    raw_uvs = np.array(instructions["uvs"], dtype=np.float32)
    if raw_uvs.ndim != 2 or raw_uvs.shape[1] != 2:
        raise ValueError("uvs must be an array of [u,v] pairs")
    # UV autocompletion fallback: if UV count mismatches vertices by a small margin, pad/truncate
    if raw_uvs.shape[0] != raw_vertices.shape[0]:
        vcount_chk = int(raw_vertices.shape[0])
        ucount_chk = int(raw_uvs.shape[0])
        diff = vcount_chk - ucount_chk
        if diff > 0:
            # too few UVs: pad by repeating the last available UV (or [0,0] if none)
            if ucount_chk > 0:
                last_uv = raw_uvs[-1]
            else:
                last_uv = np.array([0.0, 0.0], dtype=np.float32)
            pad = np.tile(last_uv, (diff, 1)).astype(np.float32)
            raw_uvs = np.vstack([raw_uvs, pad]).astype(np.float32)
            log.warning("UV count (%d) < vertex count (%d); padded %d uv entries to match.",
                        ucount_chk, vcount_chk, diff)
        elif diff < 0:
            # too many UVs: truncate extra UVs
            raw_uvs = raw_uvs[:vcount_chk, :].astype(np.float32)
            log.warning("UV count (%d) > vertex count (%d); truncated %d uv entries to match.",
                        ucount_chk, vcount_chk, -diff)
    # clamp UVs to [0,1]
    raw_uvs = np.clip(raw_uvs, 0.0, 1.0).astype(np.float32)

    if raw_vertices.ndim != 2 or raw_vertices.shape[1] != 3:
        raise ValueError("vertices must be an array of [x,y,z] triplets")
    if raw_faces.ndim != 2 or raw_faces.shape[1] != 3:
        raise ValueError("faces must be an array of [i0,i1,i2] triangles")

    vcount = raw_vertices.shape[0]
    if vcount == 0:
        raise ValueError("no vertices provided")

    # Index bounds
    if raw_faces.min() < 0 or raw_faces.max() >= vcount:
        raise ValueError("face index out of range")

    # Remove degenerate faces (duplicate indices)
    mask_deg = (raw_faces[:, 0] != raw_faces[:, 1]) & (
        raw_faces[:, 1] != raw_faces[:, 2]) & (raw_faces[:, 0] != raw_faces[:, 2])
    filtered_faces = raw_faces[mask_deg]
    removed_deg = raw_faces.shape[0] - filtered_faces.shape[0]
    if removed_deg:
        log.debug("Removed %d degenerate faces", removed_deg)
    if len(filtered_faces) == 0:
        raise ValueError("all faces are degenerate after filtering")

    # Optional: simple area check to drop zero-area triangles
    def tri_area(a, b, c):
        return np.linalg.norm(np.cross(b - a, c - a)) * 0.5

    verts = raw_vertices
    area_mask = []
    for f in filtered_faces:
        a, b, c = verts[f[0]], verts[f[1]], verts[f[2]]
        area_mask.append(tri_area(a, b, c) > 1e-9)
    filtered_faces = filtered_faces[np.array(area_mask, dtype=bool)]
    if len(area_mask) - filtered_faces.shape[0] > 0:
        log.debug("Removed %d zero-area faces",
                  len(area_mask) - filtered_faces.shape[0])
    if len(filtered_faces) == 0:
        raise ValueError("all faces had near-zero area")

    # Deduplicate vertices (simple hash on tuple) - include UV so seams are preserved
    vert_map = {}
    new_verts = []
    new_uvs = []
    remap = {}
    for idx, v in enumerate(verts):
        uv = raw_uvs[idx]
        key = (round(float(v[0]), 6), round(float(v[1]), 6), round(
            float(v[2]), 6), round(float(uv[0]), 6), round(float(uv[1]), 6))
        if key in vert_map:
            remap[idx] = vert_map[key]
        else:
            new_idx = len(new_verts)
            vert_map[key] = new_idx
            remap[idx] = new_idx
            new_verts.append(v)
            new_uvs.append(uv)
    new_verts = np.array(new_verts, dtype=np.float32)
    new_uvs = np.array(new_uvs, dtype=np.float32)

    remapped_faces = np.vectorize(lambda x: remap[int(x)])(filtered_faces)
    if len(new_verts) != vcount:
        log.debug("Deduplicated vertices: %d -> %d", vcount, len(new_verts))

    # Choose smallest index dtype
    max_index = remapped_faces.max()
    if max_index < 256:
        index_dtype = np.uint8
        component_type = 5121  # UNSIGNED_BYTE
    elif max_index < 65536:
        index_dtype = np.uint16
        component_type = 5123  # UNSIGNED_SHORT
    else:
        index_dtype = np.uint32
        component_type = 5125  # UNSIGNED_INT
    log.debug("Index component type chosen: %s (max index %d)",
              component_type, int(max_index))

    vertices = new_verts
    faces = remapped_faces.astype(index_dtype)
    uvs_arr = new_uvs

    # Compute normals (per-vertex from face normals, accumulated & normalized)
    normals_accum = np.zeros_like(new_verts)
    for f in remapped_faces:
        a, b, c = new_verts[f]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm > 0:
            n /= norm
        normals_accum[f[0]] += n
        normals_accum[f[1]] += n
        normals_accum[f[2]] += n
    # Normalize vertex normals
    norms = np.linalg.norm(normals_accum, axis=1)
    norms[norms == 0] = 1.0
    normals = (normals_accum / norms[:, None]).astype(np.float32)

    # Tangents (optional, requires UVs). Simple MikkTSpace-less approach.
    tangents = None
    if generate_tangents:
        tan1 = np.zeros((len(new_verts), 3), dtype=np.float32)
        for f in remapped_faces:
            i0, i1, i2 = f
            p0, p1, p2 = new_verts[i0], new_verts[i1], new_verts[i2]
            w0, w1, w2 = new_uvs[i0], new_uvs[i1], new_uvs[i2]
            dp1 = p1 - p0
            dp2 = p2 - p0
            duv1 = w1 - w0
            duv2 = w2 - w0
            denom = duv1[0] * duv2[1] - duv2[0] * duv1[1]
            if abs(denom) < 1e-8:
                continue
            r = 1.0 / denom
            t = (dp1 * duv2[1] - dp2 * duv1[1]) * r
            tan1[i0] += t
            tan1[i1] += t
            tan1[i2] += t
        # Orthonormalize tangents against normals
        t_norms = np.linalg.norm(tan1, axis=1)
        t_norms[t_norms == 0] = 1.0
        tan1 /= t_norms[:, None]
        tangents = tan1.astype(np.float32)
        log.debug("Generated tangents for %d vertices", len(tangents))

    return vertices, normals, uvs_arr, faces, tangents


def build_gltf(instructions: dict, output_file: str, generate_tangents: bool = False) -> None:
    """Build a GLTF/GLB file from JSON instructions.

    If the output filename ends with `.glb` (case-insensitive) a binary GLB is written.
    Otherwise a JSON-based .gltf plus embedded (base64 or BIN chunk) is written.
    """
    vertices, normals, uvs_arr, faces_arr, tangents_arr = _preprocess_mesh(
        instructions, generate_tangents)
    log.debug("Building GLTF: verts=%d faces=%d tangents=%s",
              len(vertices), len(faces_arr), bool(tangents_arr))
    vertices_flat = vertices.flatten()
    normals_flat = normals.flatten()
    uvs_flat = uvs_arr.flatten()
    faces = faces_arr.flatten()
    has_tangents = tangents_arr is not None
    tangents_flat = tangents_arr.flatten() if has_tangents else None

    # Choose component type from faces dtype
    if faces_arr.dtype == np.uint8:
        component_type = 5121
    elif faces_arr.dtype == np.uint16:
        component_type = 5123
    else:
        component_type = 5125

    # Build binary layout: positions, normals, uvs, (optional tangents), indices
    bin_parts = [vertices_flat.tobytes(), normals_flat.tobytes(),
                 uvs_flat.tobytes()]
    if has_tangents:
        bin_parts.append(tangents_flat.tobytes())
    bin_parts.append(faces.tobytes())
    bin_data = b"".join(bin_parts)

    buffer = Buffer(byteLength=len(bin_data))
    gltf = GLTF2(
        asset=Asset(version="2.0"),
        buffers=[buffer],
    )

    # Store raw binary
    gltf.set_binary_blob(bin_data)

    # BufferViews
    offset = 0
    bv_vertices = BufferView(buffer=0, byteOffset=offset,
                             byteLength=vertices_flat.nbytes, target=ARRAY_BUFFER)
    offset += vertices_flat.nbytes
    bv_normals = BufferView(buffer=0, byteOffset=offset,
                            byteLength=normals_flat.nbytes, target=ARRAY_BUFFER)
    offset += normals_flat.nbytes
    bv_uvs = BufferView(buffer=0, byteOffset=offset,
                        byteLength=uvs_flat.nbytes, target=ARRAY_BUFFER)
    offset += uvs_flat.nbytes
    bv_tangents = None
    if has_tangents:
        bv_tangents = BufferView(
            buffer=0, byteOffset=offset, byteLength=tangents_flat.nbytes, target=ARRAY_BUFFER)
        offset += tangents_flat.nbytes
    bv_faces = BufferView(
        buffer=0,
        byteOffset=offset,
        byteLength=faces.nbytes,
        target=ELEMENT_ARRAY_BUFFER,
    )
    # pygltflib uses camelCase 'bufferViews'
    gltf.bufferViews.extend([bv_vertices, bv_normals, bv_uvs])
    if has_tangents:
        gltf.bufferViews.append(bv_tangents)
    gltf.bufferViews.append(bv_faces)

    # Accessors
    # Compute per-component min/max for VEC3 accessor
    v3 = vertices_flat.reshape(-1, 3)
    vmin = v3.min(axis=0).astype(float).tolist()
    vmax = v3.max(axis=0).astype(float).tolist()
    vert_count = vertices_flat.size // 3
    acc_vertices = Accessor(bufferView=0, componentType=5126,
                            count=vert_count, type="VEC3", min=vmin, max=vmax)
    acc_normals = Accessor(bufferView=1, componentType=5126,
                           count=vert_count, type="VEC3")
    acc_uvs = Accessor(bufferView=2, componentType=5126,
                       count=vert_count, type="VEC2")
    if has_tangents:
        acc_tangents = Accessor(
            bufferView=3, componentType=5126, count=vert_count, type="VEC3")
        index_accessor_position = 4
        gltf.accessors.extend(
            [acc_vertices, acc_normals, acc_uvs, acc_tangents])
    else:
        index_accessor_position = 3
        gltf.accessors.extend([acc_vertices, acc_normals, acc_uvs])
    acc_faces = Accessor(bufferView=index_accessor_position,
                         componentType=component_type, count=faces.size, type="SCALAR")
    gltf.accessors.append(acc_faces)

    # Mesh
    attributes = {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}
    if has_tangents:
        attributes["TANGENT"] = 3
        indices_accessor = 4
    else:
        indices_accessor = 3
    primitive = Primitive(attributes=attributes, indices=indices_accessor)
    mesh = Mesh(primitives=[primitive])
    gltf.meshes.append(mesh)

    # Node + Scene
    node = Node(mesh=0)
    gltf.nodes.append(node)
    gltf.scenes.append(Scene(nodes=[0]))
    gltf.scene = 0

    if output_file.lower().endswith('.glb'):
        gltf.save_binary(output_file)
    else:
        gltf.save(output_file)
    log.info("Wrote GLTF file: %s", output_file)


def build_obj(instructions: dict, output_file: str, generate_tangents: bool = False) -> None:
    """Build a Wavefront OBJ file (with optional MTL) from JSON instructions."""
    vertices, normals, uvs_arr, faces_arr, tangents_arr = _preprocess_mesh(
        instructions, generate_tangents)
    log.debug("Building OBJ: verts=%d faces=%d", len(vertices), len(faces_arr))
    # OBJ indices are 1-based
    base_name = os.path.splitext(output_file)[0]
    mtl_name = base_name + ".mtl"
    obj_lines = [f"mtllib {os.path.basename(mtl_name)}", "o polygen_object"]
    for v in vertices:
        obj_lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for vt in uvs_arr:
        obj_lines.append(f"vt {vt[0]:.6f} {vt[1]:.6f}")
    for n in normals:
        obj_lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    obj_lines.append("usemtl material_0")
    # faces
    # f v/vt/vn triplets
    for tri in faces_arr:
        i0, i1, i2 = (tri + 1).tolist()
        obj_lines.append(f"f {i0}/{i0}/{i0} {i1}/{i1}/{i1} {i2}/{i2}/{i2}")

    # Write OBJ
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(obj_lines) + "\n")

    # Simple MTL with first material color if present
    mats = instructions.get("materials", [])
    if mats:
        col = mats[0].get("color", [0.8, 0.8, 0.8, 1.0])
    else:
        col = [0.8, 0.8, 0.8, 1.0]
    kd = col[:3]
    mtl_lines = ["newmtl material_0",
                 f"Kd {kd[0]:.6f} {kd[1]:.6f} {kd[2]:.6f}", "d 1.0"]
    with open(mtl_name, "w", encoding="utf-8") as f:
        f.write("\n".join(mtl_lines) + "\n")
    log.info("Wrote OBJ+MTL: %s, %s", output_file, mtl_name)


def build_model(instructions: dict, output_file: str, generate_tangents: bool = False) -> None:
    ext = os.path.splitext(output_file.lower())[1]
    if ext in (".gltf", ".glb"):
        return build_gltf(instructions, output_file, generate_tangents=generate_tangents)
    if ext == ".obj":
        return build_obj(instructions, output_file, generate_tangents=generate_tangents)
    raise ValueError(f"Unsupported output format: {ext}")
