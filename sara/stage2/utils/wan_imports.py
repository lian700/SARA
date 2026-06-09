"""
Lazy import helper for Wan2.2 native modules.

Problem: ``wan/__init__.py`` eagerly imports all pipelines (WanT2V, WanI2V, …)
and ``wan.modules`` pulls in ``flash_attn`` — none of which are needed for
training.  We only need a handful of leaf modules (model, vae, t5, scheduler).

Solution: register lightweight *stub* packages in ``sys.modules`` so that
``from wan.modules.model import WanModel`` resolves the .py file directly
without executing ``wan/__init__.py`` or ``wan/modules/__init__.py``.

Usage — call once, at the top of any script / module, **before** any
``from wan.…`` import::

    from sara.stage2.utils.wan_imports import setup_wan
    setup_wan()

    # now these work without heavy side-effects:
    from wan.modules.model import WanModel, WanAttentionBlock
    from wan.modules.vae2_1 import Wan2_1_VAE
"""

import os
import sys
import types
from pathlib import Path

# Wan2.2 source root, relative to the repo layout:
#   <repo>/sara/stage2/utils/wan_imports.py  →  <repo>/Wan2.2
# The exact path can be overridden by the SARA_WAN_SRC env var (recommended)
# or by passing wan_src= to setup_wan().
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_WAN_SRC = str(_REPO_ROOT / "Wan2.2")

_STUB_PACKAGES = (
    "wan",
    "wan.modules",
    "wan.utils",
    "wan.configs",
    "wan.distributed",
)

_setup_done = False
_resolved_src: str | None = None


def setup_wan(wan_src: str | None = None) -> str:
    """Register Wan2.2 stub packages so leaf-module imports work.

    Parameters
    ----------
    wan_src : str, optional
        Override path to the Wan2.2 source tree. Resolution order:

        1. Explicit ``wan_src=`` argument
        2. ``SARA_WAN_SRC`` environment variable
        3. ``<repo>/Wan2.2`` (auto-detected from this file's location)

    Returns
    -------
    str
        The resolved Wan2.2 source path (useful for logging).
    """
    global _setup_done, _resolved_src
    if _setup_done and _resolved_src is not None:
        return _resolved_src

    src = wan_src or os.environ.get("SARA_WAN_SRC") or _DEFAULT_WAN_SRC
    src = os.path.abspath(src)
    if not os.path.isdir(src):
        raise FileNotFoundError(
            f"Wan2.2 source not found at {src!r}. "
            "Set SARA_WAN_SRC env var, pass wan_src= to setup_wan(), "
            "or place the Wan2.2 source tree at <repo-root>/Wan2.2."
        )

    # Add to sys.path so Python can find .py files inside Wan2.2/
    if src not in sys.path:
        sys.path.insert(0, src)

    # Inject stub packages — avoids executing wan/__init__.py
    for pkg_name in _STUB_PACKAGES:
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [os.path.join(src, *pkg_name.split("."))]
            mod.__package__ = pkg_name
            sys.modules[pkg_name] = mod

    _setup_done = True
    _resolved_src = src
    return src
