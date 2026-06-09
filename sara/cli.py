"""Tiny YAML → argparse-flag converter.

Used by the launch scripts in ``scripts/`` so that experiment hyperparameters
live in versioned YAML files under ``configs/`` instead of being hard-coded
into shell scripts.

Conventions:
  * Each top-level YAML key becomes a ``--key`` flag.
  * ``bool`` values become bare flags when ``True`` and are skipped when ``False``.
  * ``None`` values are skipped (use the train script's default).
  * ``list`` values are expanded as ``--key v1 v2 ...``.
  * ``${VAR}`` and ``$VAR`` inside string values are expanded from the
    process environment, so you can write ``output_dir: ${SARA_OUTPUT_ROOT}/run1``.

Usage from a shell script::

    ARGS=$(python -m sara.cli configs/stage1_sara.yaml)
    torchrun --nproc_per_node=8 -m sara.stage1.train $ARGS

Usage from Python::

    from sara.cli import yaml_to_args
    args = yaml_to_args("configs/stage1_sara.yaml")
"""
from __future__ import annotations

import os
import shlex
import sys
from typing import Any, List

import yaml


def _expand(value: Any) -> Any:
    """Recursively expand ``${VAR}`` / ``$VAR`` in string values."""
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def yaml_to_args(path: str) -> List[str]:
    """Read a YAML file and return a list of argparse-style flags."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Top-level of {path} must be a mapping; got {type(cfg)}")

    args: List[str] = []
    for key, value in cfg.items():
        value = _expand(value)
        if value is None:
            continue
        flag = f"--{key}"
        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue
        if isinstance(value, list):
            args.append(flag)
            args.extend(str(v) for v in value)
            continue
        args.extend([flag, str(value)])
    return args


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: python -m sara.cli <config.yaml>", file=sys.stderr)
        sys.exit(2)
    args = yaml_to_args(sys.argv[1])
    print(" ".join(shlex.quote(a) for a in args))


if __name__ == "__main__":
    main()
