"""Single-round Squid SBS & phenotype QC and optical settings optimization using brieflow."""

import os
import sys
from pathlib import Path

CHANNELS = ["DAPI", "MiSeq_G", "MiSeq_T", "MiSeq_A", "MiSeq_C"]
BASES = "GTAC"
PAIRS = {"GT": ("G", "T"), "AC": ("A", "C")}


def resolve_brieflow_workflow() -> str | None:
    """Locate a brieflow ``workflow/`` directory from env or sibling checkouts."""
    env = os.environ.get("BRIEFLOW_WORKFLOW")
    if env:
        return str(Path(env).expanduser())
    pkg_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path.cwd() / "brieflow" / "workflow",
        pkg_root / "brieflow" / "workflow",
        pkg_root.parent / "brieflow" / "workflow",
    ]
    for cand in candidates:
        if (cand / "lib" / "sbs" / "call_reads.py").is_file():
            return str(cand)
    return None


BRIEFLOW_WORKFLOW = resolve_brieflow_workflow()
if BRIEFLOW_WORKFLOW and BRIEFLOW_WORKFLOW not in sys.path:
    sys.path.insert(0, BRIEFLOW_WORKFLOW)


def brieflow_has_float_unmix() -> bool:
    """Return True if brieflow ``call_reads`` avoids int truncation (brieflow >= 1.5.3)."""
    try:
        import inspect

        from lib.sbs import call_reads as _cr

        src = inspect.getsource(_cr.transform_percentiles)
        return ".astype(int)" not in src
    except Exception:
        return False
