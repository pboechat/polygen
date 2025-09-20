import argparse
import logging
import logging.config

from polygen.llm_client import query_llm
from polygen.model_builder import build_model
from polygen.validation import (InstructionValidationError,
                                normalize_instructions, validate_instructions)


def _logging_config(level: str):
    lvl = getattr(logging, level.upper(), logging.INFO)
    config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": "%(asctime)s %(levelname)s %(name)s - %(message)s",
                "datefmt": "%H:%M:%S",
            }
        },
        "handlers": {
            "stdout": {
                "class": "logging.StreamHandler",
                "level": "DEBUG",
                "formatter": "standard",
                "stream": "ext://sys.stdout",
            }
        },
        "root": {"level": lvl, "handlers": ["stdout"]},
    }
    logging.config.dictConfig(config)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="polygen",
        description="Generate a low-poly 3D model from a text prompt.",
    )
    parser.add_argument("prompt", help="Text prompt to describe the 3D object")
    parser.add_argument(
        "-o",
        "--output",
        default="output.gltf",
        help="Output file path; extension determines format (.gltf/.glb/.obj). Default: output.gltf",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        metavar="SECONDS",
        help="Request timeout in seconds for LLM call (default: 600)",
    )
    parser.add_argument(
        "--tangents",
        action="store_true",
        help="Generate tangents (requires UVs in model; will be skipped with warning if absent)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (default: INFO)",
    )
    parser.add_argument(
        "--force-stream",
        action="store_true",
        help="Force streaming mode when querying the LLM (mitigates truncation)",
    )

    args = parser.parse_args()

    _logging_config(args.log_level)
    log = logging.getLogger("polygen.app")

    prompt: str = args.prompt
    output: str = args.output
    timeout: int = max(1, args.timeout)  # ensure positive

    log.info("Querying LLM with prompt: %s", prompt)
    instructions = query_llm(prompt, timeout=timeout,
                             force_stream=args.force_stream)
    # Normalize small LLM artifacts (e.g., -0.035 in face indices) before validation
    instructions = normalize_instructions(instructions)
    log.debug("LLM raw instructions keys: %s", list(instructions.keys()))
    log.info("Validating instructions schema")
    try:
        validate_instructions(instructions)
    except InstructionValidationError as e:
        log.error("Validation failed: %s", e)
        return
    log.info("Building model at %s", output)
    build_model(instructions, output, generate_tangents=args.tangents)
    log.info("File written: %s", output)


if __name__ == "__main__":
    main()
