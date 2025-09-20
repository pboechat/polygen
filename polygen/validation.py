from __future__ import annotations

import logging

from jsonschema import Draft202012Validator

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["vertices", "faces", "uvs", "materials"],
    "additionalProperties": False,
    "properties": {
        "vertices": {
            "type": "array",
            "minItems": 3,
            "maxItems": 500,
            "items": {
                "type": "array",
                "prefixItems": [
                    {"type": "number"},
                    {"type": "number"},
                    {"type": "number"}
                ],
                "items": False,
                "minItems": 3,
                "maxItems": 3
            }
        },
        "faces": {
            "type": "array",
            "minItems": 1,
            "maxItems": 5000,
            "items": {
                "type": "array",
                "prefixItems": [
                    {"type": "integer", "minimum": 0},
                    {"type": "integer", "minimum": 0},
                    {"type": "integer", "minimum": 0}
                ],
                "items": False,
                "minItems": 3,
                "maxItems": 3
            }
        },
        "uvs": {
            "type": "array",
            "minItems": 3,
            "maxItems": 500,
            "items": {
                "type": "array",
                "prefixItems": [
                    {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    {"type": "number", "minimum": 0.0, "maximum": 1.0}
                ],
                "items": False,
                "minItems": 2,
                "maxItems": 2
            }
        },
        "materials": {
            "type": "array",
            "minItems": 1,
            "maxItems": 32,
            "items": {
                "type": "object",
                "required": ["name", "color"],
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "minLength": 1, "maxLength": 64, "pattern": "^[A-Za-z0-9 _.-]{1,64}$"},
                    "color": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0}
                    }
                }
            }
        }
    }
}

_validator = Draft202012Validator(SCHEMA)


class InstructionValidationError(Exception):
    pass


def validate_instructions(data: dict) -> None:
    """Validate LLM JSON instructions against schema.

    Raises InstructionValidationError with a concise message if invalid.
    """
    errors = sorted(_validator.iter_errors(data), key=lambda e: e.path)
    if errors:
        msgs = []
        for err in errors[:10]:  # limit noise
            loc = "/".join([str(p) for p in err.path]) or "<root>"
            msgs.append(f"{loc}: {err.message}")
        more = len(errors) - 10
        if more > 0:
            msgs.append(f"... ({more} more errors)")
        raise InstructionValidationError(
            "Schema validation failed:\n" + "\n".join(msgs))


_log = logging.getLogger("polygen.validation")


def normalize_instructions(data: dict) -> dict:
    """Coerce minor LLM mistakes into valid schema shape before validation.

    - Faces: if indices are floats, cast to nearest int. Clamp to [0, len(vertices)-1].
    This aims to fix small non-integer/negative artifacts like -0.035.
    """
    if not isinstance(data, dict):
        return data
    verts = data.get("vertices")
    faces = data.get("faces")
    if not isinstance(verts, list) or not isinstance(faces, list):
        return data
    vcount = len(verts)
    if vcount <= 0:
        return data

    changed = 0
    clamped_lo = 0
    clamped_hi = 0
    new_faces = []
    for f in faces:
        if not isinstance(f, (list, tuple)) or len(f) != 3:
            new_faces.append(f)
            continue
        new_triplet = []
        for x in f:
            if not isinstance(x, int):
                try:
                    xi = int(round(float(x)))
                except Exception:
                    xi = 0
                changed += 1
            else:
                xi = x
            if xi < 0:
                xi = 0
                clamped_lo += 1
            if xi >= vcount:
                xi = vcount - 1
                clamped_hi += 1
            new_triplet.append(xi)
        new_faces.append(new_triplet)
    if changed or clamped_lo or clamped_hi:
        _log.warning(
            "Normalized faces: coerced=%d clamped_lo=%d clamped_hi=%d",
            changed,
            clamped_lo,
            clamped_hi,
        )
        data = dict(data)
        data["faces"] = new_faces
    return data
    return data
