"""Direct TCP bridge to Squid's MicroscopeControlServer (127.0.0.1:5050) and live auto-optimizer.

Uses the verified `live_controller.set_microscope_mode(cfg)` path via `python_exec` so candidate
settings actually take effect without mutating saved Squid channel profiles. Respects the ~150 ms
software-trigger floor (reducing laser power instead of exposure when a channel clips below 160 ms),
runs a fast DAPI preflight gate on FOV 0, monitors focus drift across iterations, and ranks every
iteration using the locked `objective.py` evaluator.
"""

import json
import math
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from squid_optimizer import BASES
from squid_optimizer.call import CallParams, segment
from squid_optimizer.check import focus_metric
from squid_optimizer.io import list_fields, load_field
from squid_optimizer.objective import (
    SBSGates,
    evaluate_phenotype_objective,
    evaluate_sbs_objective,
    sbs_rank_key,
)
from squid_optimizer.phenotype import (
    SAT_LIMIT as PHENO_SAT_LIMIT,
)
from squid_optimizer.phenotype import (
    evaluate_phenotype_field,
    list_phenotype_fields,
    load_phenotype_field,
)
from squid_optimizer.snr import (
    SAT_LIMIT as SBS_SAT_LIMIT,
)
from squid_optimizer.snr import (
    channel_features,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5050
MAX_BUFFER_SIZE = 10 * 1024 * 1024
EXPOSURE_FLOOR_MS = 150.0  # software-trigger camera floor verified on this Squid
MAX_EXPOSURE_MS = 1000.0
MIN_POWER_PCT = 10.0
FOCUS_DRIFT_RATIO = 0.65  # abort if DAPI focus falls below 65% of iter-1 focus

SBS_CHANNEL_MAP = {
    "DAPI": "DAPI",
    "G": "MiSeq G",
    "T": "MiSeq T",
    "A": "MiSeq A",
    "C": "MiSeq C",
}
SBS_FILE_MAP = {
    "DAPI": "DAPI",
    "G": "MiSeq_G",
    "T": "MiSeq_T",
    "A": "MiSeq_A",
    "C": "MiSeq_C",
}

DEFAULT_4X_SBS_SPECS: list[dict[str, Any]] = [
    {"name": "DAPI", "file_tag": "DAPI", "exposure_ms": 50.0, "power_pct": 10.0, "gain": 10.0},
    {
        "name": "MiSeq G",
        "file_tag": "MiSeq_G",
        "exposure_ms": 300.0,
        "power_pct": 100.0,
        "gain": 10.0,
    },
    {
        "name": "MiSeq T",
        "file_tag": "MiSeq_T",
        "exposure_ms": 600.0,
        "power_pct": 100.0,
        "gain": 10.0,
    },
    {
        "name": "MiSeq A",
        "file_tag": "MiSeq_A",
        "exposure_ms": 100.0,
        "power_pct": 90.0,
        "gain": 10.0,
    },
    {
        "name": "MiSeq C",
        "file_tag": "MiSeq_C",
        "exposure_ms": 500.0,
        "power_pct": 90.0,
        "gain": 10.0,
    },
]


class SquidClient:
    """Zero-dependency TCP client for Squid's MicroscopeControlServer."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
        """Initialize TCP connection parameters for Squid's control server."""
        self.host = host
        self.port = port

    def send(self, command: str, params: dict | None = None, timeout: float = 30.0) -> dict:
        """Send one JSON command over TCP and return the decoded response dict."""
        req = {"command": command, "params": params or {}}
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(timeout)
                sock.connect((self.host, self.port))
                sock.sendall((json.dumps(req) + "\n").encode("utf-8"))
                buf = b""
                while True:
                    chunk = sock.recv(8192)
                    if not chunk:
                        break
                    buf += chunk
                    if len(buf) > MAX_BUFFER_SIZE:
                        return {"success": False, "error": "Response too large"}
                    if b"\n" in buf:
                        break
                return json.loads(buf.decode("utf-8").strip())
        except ConnectionRefusedError:
            return {
                "success": False,
                "error": f"Squid GUI TCP server ({self.host}:{self.port}) is not reachable.",
            }
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def python_exec(self, code: str, timeout: float = 30.0) -> dict:
        """Execute a flat Python snippet inside Squid's GUI process."""
        return self.send("python_exec", {"code": code}, timeout=timeout)

    def get_full_status(self) -> dict:
        """Query Squid connection, python_exec state, stage position, objective, and channels."""
        ping = self.send("ping", timeout=2.0)
        if not ping.get("success"):
            return {
                "connected": False,
                "python_exec_enabled": False,
                "error": ping.get("error", "Not connected"),
                "objective": None,
                "position": None,
                "channels": [],
            }
        st = self.send("get_status", timeout=5.0)
        pe = self.send("get_python_exec_status", timeout=5.0)
        ch_list = self.send("get_channels", timeout=5.0)
        pe_enabled = (
            bool(pe.get("result", {}).get("enabled", False)) if pe.get("success") else False
        )
        objective = st.get("result", {}).get("objective") if st.get("success") else None
        position = st.get("result", {}).get("position") if st.get("success") else None
        names = ch_list.get("result", {}).get("channels", []) if ch_list.get("success") else []

        detailed_channels = []
        if pe_enabled:
            code = (
                "obj = objective_store.current_objective\n"
                "chs = live_controller.get_channels(obj)\n"
                "out = []\n"
                "for ch in chs:\n"
                "    out.append({\n"
                "        'name': ch.name,\n"
                "        'exposure_ms': float(ch.exposure_time),\n"
                "        'power_pct': float(ch.illumination_intensity),\n"
                "        'gain': float(ch.analog_gain),\n"
                "        'filter_slot': getattr(ch, 'filter_position', None),\n"
                "    })\n"
                "result = {'objective': obj, 'channels': out}\n"
            )
            res = self.python_exec(code, timeout=10.0)
            if res.get("success") and isinstance(res.get("result", {}).get("result"), dict):
                detailed_channels = res["result"]["result"].get("channels", [])
        if not detailed_channels:
            detailed_channels = [
                {
                    "name": n,
                    "exposure_ms": None,
                    "power_pct": None,
                    "gain": None,
                    "filter_slot": None,
                }
                for n in names
            ]
        return {
            "connected": True,
            "python_exec_enabled": pe_enabled,
            "error": None,
            "objective": objective,
            "position": position,
            "channels": detailed_channels,
        }

    def snap_fov_channels(
        self,
        save_dir: Path,
        well: str,
        fov_idx: int,
        x_mm: float,
        y_mm: float,
        channel_specs: list[dict[str, Any]],
    ) -> dict:
        """Move to (x_mm, y_mm), snap requested channels via set_microscope_mode, and save TIFFs.

        Reads back applied exposure/power per channel and always restores DAPI + turns off
        illumination in `finally:`.
        """
        (save_dir / "0").mkdir(parents=True, exist_ok=True)
        specs_json = json.dumps(channel_specs)
        base_str = json.dumps(str(save_dir))
        well_str = json.dumps(well)
        code = (
            f"specs = json.loads({json.dumps(specs_json)})\n"
            f"base = {base_str}\n"
            f"well = {well_str}\n"
            f"fov = {int(fov_idx)}\n"
            "obj = objective_store.current_objective\n"
            f"microscope.stage.move_x_to({float(x_mm):.5f})\n"
            f"microscope.stage.move_y_to({float(y_mm):.5f})\n"
            "microscope._wait_for_microcontroller()\n"
            "saved = []\n"
            "applied = []\n"
            "try:\n"
            "    for sp in specs:\n"
            "        cfg = live_controller.get_channel_by_name(obj, sp['name'])\n"
            "        if cfg is None:\n"
            "            raise RuntimeError('Channel not found: ' + sp['name'])\n"
            "        if sp.get('exposure_ms') is not None:\n"
            "            cfg.exposure_time = float(sp['exposure_ms'])\n"
            "        if sp.get('power_pct') is not None:\n"
            "            cfg.illumination_intensity = float(sp['power_pct'])\n"
            "        if sp.get('gain') is not None:\n"
            "            cfg.analog_gain = float(sp['gain'])\n"
            "        live_controller.set_microscope_mode(cfg)\n"
            "        microscope._wait_for_microcontroller()\n"
            "        img = microscope.acquire_image()\n"
            "        out_path = base + '/0/' + well + '_' + str(fov) + '_0_' + sp['file_tag']\n"
            "        microscope.save_image(img, out_path)\n"
            "        saved.append(out_path)\n"
            "        applied.append({\n"
            "            'name': sp['name'],\n"
            "            'exposure_ms': float(cfg.exposure_time),\n"
            "            'power_pct': float(cfg.illumination_intensity),\n"
            "            'gain': float(cfg.analog_gain),\n"
            "        })\n"
            "finally:\n"
            "    live_controller.turn_off_illumination()\n"
            "    dapi_cfg = live_controller.get_channel_by_name(obj, 'DAPI')\n"
            "    if dapi_cfg is not None:\n"
            "        live_controller.set_microscope_mode(dapi_cfg)\n"
            "result = {'saved': saved, 'applied': applied}\n"
        )
        return self.python_exec(code, timeout=45.0)


def _grid_positions(x0: float, y0: float, n_fovs: int, step_mm: float) -> list[tuple[float, float]]:
    """Generate a compact grid of `n_fovs` stage coordinates centered near (x0, y0)."""
    side = max(1, math.ceil(math.sqrt(n_fovs)))
    pts = []
    for r in range(side):
        for c in range(side):
            if len(pts) >= n_fovs:
                break
            dx = (c - (side - 1) / 2.0) * step_mm
            dy = (r - (side - 1) / 2.0) * step_mm
            pts.append((x0 + dx, y0 + dy))
    return pts


def _adjust_exposure_or_power(
    exp_ms: float,
    power_pct: float,
    factor: float,
    max_exposure_ms: float = MAX_EXPOSURE_MS,
) -> tuple[float, float, str]:
    """Scale signal by `factor`, respecting the 150 ms software-trigger floor and exposure cap."""
    if factor < 1.0:
        if exp_ms > EXPOSURE_FLOOR_MS * 1.1:
            new_exp = max(EXPOSURE_FLOOR_MS, round(exp_ms * factor, 0))
            rem = factor / (new_exp / exp_ms)
            new_pwr = max(MIN_POWER_PCT, round(power_pct * rem, 0)) if rem < 0.92 else power_pct
        else:
            new_exp = exp_ms
            new_pwr = max(MIN_POWER_PCT, round(power_pct * factor, 0))
        return (
            float(new_exp),
            float(new_pwr),
            f"{exp_ms:.0f}ms/{power_pct:.0f}% -> {new_exp:.0f}ms/{new_pwr:.0f}%",
        )
    new_pwr = power_pct
    rem = factor
    if power_pct < 90.0:
        new_pwr = min(100.0, round(power_pct * rem, 0))
        rem = factor / (new_pwr / max(power_pct, 1.0))
    eff_start = max(exp_ms, EXPOSURE_FLOOR_MS)
    new_exp = min(max_exposure_ms, round(eff_start * rem, 0))
    return (
        float(new_exp),
        float(new_pwr),
        f"{exp_ms:.0f}ms/{power_pct:.0f}% -> {new_exp:.0f}ms/{new_pwr:.0f}%",
    )


def format_recommended_settings(best: dict | None) -> str:
    """Format a human-readable channel settings table ready to enter in Squid GUI."""
    if not best or not best.get("specs"):
        return "No feasible settings found."
    lines = [
        f"Recommended Squid settings (iter {best.get('iter', '?')}, "
        f"score={best.get('score', float('nan')):.2f}, "
        f"verdict={best.get('verdict', '?')})",
        "Saved Squid profiles were NOT modified.",
        "",
        f"{'Channel':<16} {'Exposure (ms)':>14} {'Power (%)':>10} {'Gain':>6}",
        "-" * 50,
    ]
    for sp in best["specs"]:
        lines.append(
            f"{sp['name']:<16} {float(sp['exposure_ms']):14.0f} "
            f"{float(sp['power_pct']):10.0f} {float(sp.get('gain', 10.0)):6.0f}"
        )
    return "\n".join(lines) + "\n"


def _preflight_dapi(
    sq: SquidClient,
    out_root: Path,
    pos_xy: tuple[float, float],
    specs: list[dict[str, Any]],
    dapi_channel: str,
    params: CallParams,
    gates: SBSGates,
) -> tuple[int, float]:
    """Snap DAPI once at FOV 0 and fail fast if out of focus or on an empty well."""
    dapi_sp = next(
        (s for s in specs if s["file_tag"] == dapi_channel or s["name"] == dapi_channel), None
    )
    if dapi_sp is None:
        return -1, float("nan")
    pf_dir = out_root / "_preflight"
    resp = sq.snap_fov_channels(pf_dir, "A1", 0, pos_xy[0], pos_xy[1], [dapi_sp])
    if not resp.get("success"):
        raise RuntimeError(f"Preflight DAPI snap failed: {resp.get('error')}")
    import tifffile

    img_path = pf_dir / "0" / f"A1_0_0_{dapi_sp['file_tag']}.tiff"
    if not img_path.is_file():
        return -1, float("nan")
    dapi = tifffile.imread(img_path)
    n_nuc = int(segment(dapi, params).max())
    foc = focus_metric(dapi)
    if n_nuc < gates.min_nuclei_fail:
        raise RuntimeError(
            f"Preflight failed at FOV 0: only {n_nuc} nuclei segmented "
            f"(min {gates.min_nuclei_fail}). Check focus, stage position, or --nuclei-area."
        )
    if foc < gates.min_focus_fail:
        raise RuntimeError(
            f"Preflight failed at FOV 0: DAPI out of focus "
            f"(focus {foc:.4f} < {gates.min_focus_fail}). Refocus before optimizing."
        )
    return n_nuc, foc


def propose_next_sbs_specs(
    specs: list[dict[str, Any]],
    ev: dict,
    target_snr: float,
    iteration: int,
    max_exposure_ms: float = MAX_EXPOSURE_MS,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Propose next SBS channel settings using a two-stage physics-aware controller.

    Stage 1 (iter 1): desaturate all clipped channels AND lift severely dim channels in parallel.
    Stage 2 (iter 2+): desaturate any clipped channel, else boost the `min_eff_snr` bottleneck via
    its dominant raw noise contributor (never raising G together with T when T is the bottleneck).
    """
    next_specs = [dict(s) for s in specs]
    spec_by_base = {
        b: next((s for s in next_specs if s["file_tag"] == SBS_FILE_MAP[b]), None) for b in BASES
    }
    summary = ev["summary"]
    unmixed = ev.get("unmixed") or {}
    sat = {b: float(summary.get(f"sat_{b}", 0.0)) for b in BASES}
    spot_sat = {b: float(summary.get(f"spot_sat_{b}", 0.0)) for b in BASES}
    snr = {b: float(summary.get(f"snr_{b}", np.nan)) for b in BASES}
    eff = {b: float(summary.get(f"eff_snr_{b}", np.nan)) for b in BASES}
    notes: list[str] = []

    # Step A: always pull back any saturated base channel first (whole-frame or bright spots)
    clipped = False
    for b in BASES:
        sp = spec_by_base[b]
        if sp and (sat[b] > SBS_SAT_LIMIT or spot_sat[b] > 0.02):
            ne, npw, note = _adjust_exposure_or_power(
                sp["exposure_ms"], sp["power_pct"], 0.55, max_exposure_ms=max_exposure_ms
            )
            if ne != sp["exposure_ms"] or npw != sp["power_pct"]:
                sp["exposure_ms"], sp["power_pct"] = ne, npw
                notes.append(
                    f"Adjusting {b} (saturated px={sat[b]:.2%}, spots={spot_sat[b]:.1%}): {note}"
                )
                clipped = True

    # Step B: on iter 1, also lift severely dim non-clipped channels in parallel
    if iteration == 1 and not clipped:
        boosted_any = False
        for b in BASES:
            sp = spec_by_base[b]
            e_val = eff[b]
            if sp and np.isfinite(e_val) and e_val < 0.7 * target_snr:
                # If T is weak, boost T directly rather than raising G
                boost = min(max(target_snr / max(e_val, 1.0), 1.4), 2.5)
                ne, npw, note = _adjust_exposure_or_power(
                    sp["exposure_ms"], sp["power_pct"], boost, max_exposure_ms=max_exposure_ms
                )
                if ne != sp["exposure_ms"] or npw != sp["power_pct"]:
                    sp["exposure_ms"], sp["power_pct"] = ne, npw
                    notes.append(f"Stage-1 boost {b} (eff_snr {e_val:.1f}): {note}")
                    boosted_any = True
        if boosted_any:
            return next_specs, notes

    if clipped:
        return next_specs, notes

    # Step C: Stage-2 bottleneck refinement via dominant raw noise contributor
    weak = unmixed.get("bottleneck") or min(BASES, key=lambda b: snr[b])
    contrib = unmixed.get("noise_contributors", {}).get(weak, {})
    src = max(contrib, key=contrib.get) if contrib else weak
    # Never raise G to fix a T bottleneck (paired truth showed raising G+T hurts T)
    if weak == "T" and src == "G":
        src = "T"
    sp = spec_by_base.get(src)
    if sp:
        score = float(ev.get("score", 0.0))
        finite_eff = [v for v in eff.values() if np.isfinite(v)]
        med_eff = float(np.median(finite_eff)) if finite_eff else target_snr
        boost = min(max(max(target_snr, med_eff) / max(score, 1.0), 1.35), 2.4)
        ne, npw, note = _adjust_exposure_or_power(
            sp["exposure_ms"], sp["power_pct"], boost, max_exposure_ms=max_exposure_ms
        )
        if ne != sp["exposure_ms"] or npw != sp["power_pct"]:
            sp["exposure_ms"], sp["power_pct"] = ne, npw
            notes.append(f"Boosting bottleneck {weak} via raw {src}: {note}")
    return next_specs, notes


def run_live_optimization(
    mode: str,
    out_root: Path,
    channel_specs: list[dict[str, Any]],
    n_fovs: int = 4,
    step_mm: float = 2.0,
    positions: list[tuple[float, float]] | None = None,
    max_iters: int = 4,
    target_snr: float = 12.0,
    max_exposure_ms: float = MAX_EXPOSURE_MS,
    nuclei_area: tuple[int, int] = (20, 700),
    dapi_channel: str = "DAPI",
    cyto_channel: str | None = None,
    run_preflight: bool = True,
    stop_event: threading.Event | None = None,
    on_update: Callable[[dict], None] | None = None,
    client: SquidClient | None = None,
) -> dict:
    """Iterative live auto-optimization on fixed FOVs (never modifies saved channel profiles)."""
    sq = client or SquidClient()
    stop_event = stop_event or threading.Event()
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    logs: list[str] = []
    iterations: list[dict] = []

    def emit(msg: str, **extra):
        logs.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        if on_update:
            on_update({"logs": list(logs), "iterations": list(iterations), **extra})

    st = sq.get_full_status()
    if not st["connected"]:
        raise RuntimeError(st["error"] or "Squid TCP server not connected")
    if not st["python_exec_enabled"]:
        raise RuntimeError(
            "Enable Settings -> Enable MCP Python Exec in the Squid GUI "
            "before running live auto-optimize."
        )

    pos = st["position"]
    x0, y0 = float(pos["x_mm"]), float(pos["y_mm"])
    fov_coords = list(positions) if positions else _grid_positions(x0, y0, n_fovs, step_mm)
    emit(
        f"Connected ({st['objective']}); locking {len(fov_coords)} fixed FOVs around "
        f"({x0:.2f}, {y0:.2f}) mm."
    )

    specs = [dict(s) for s in channel_specs]
    params = CallParams(nuclei_area_min=nuclei_area[0], nuclei_area_max=nuclei_area[1])
    gates = SBSGates()

    if run_preflight and fov_coords:
        pf_nuc, pf_foc = _preflight_dapi(
            sq, out_root, fov_coords[0], specs, dapi_channel, params, gates
        )
        if pf_nuc >= 0:
            emit(f"Preflight PASS at FOV 0: {pf_nuc:,} nuclei, focus={pf_foc:.4f}.")

    best_iter = None
    ref_focus: float | None = None

    try:
        for it in range(1, max_iters + 1):
            if stop_event.is_set():
                emit("Stopped by user.")
                break

            iter_dir = out_root / f"iter_{it}"
            emit(
                f"Iteration {it}/{max_iters}: acquiring {len(fov_coords)} FOVs...",
                current_iter=it,
                current_specs=specs,
            )
            for idx, (fx, fy) in enumerate(fov_coords):
                if stop_event.is_set():
                    break
                resp = sq.snap_fov_channels(iter_dir, "A1", idx, fx, fy, specs)
                if not resp.get("success"):
                    raise RuntimeError(f"Snap failed at FOV {idx}: {resp.get('error')}")
                emit(f"  Snapped FOV {idx + 1}/{len(fov_coords)} at ({fx:.2f}, {fy:.2f}) mm")

            if stop_event.is_set():
                emit("Stopped by user before scoring.")
                break

            emit(f"Iteration {it}: scoring with brieflow...")
            if mode == "sbs":
                fields = list_fields(iter_dir)
                f_dicts = []
                for w, f in fields:
                    data = load_field(iter_dir, w, f)
                    feat = channel_features(data, params)
                    feat["focus"] = focus_metric(data[0])
                    f_dicts.append({"well": w, "fov": f, **feat})

                ev = evaluate_sbs_objective(f_dicts, gates=gates)
                summary = ev["summary"]
                cur_focus = float(summary.get("focus", np.nan))
                if ref_focus is None and np.isfinite(cur_focus):
                    ref_focus = cur_focus
                elif (
                    ref_focus is not None
                    and np.isfinite(cur_focus)
                    and cur_focus < FOCUS_DRIFT_RATIO * ref_focus
                ):
                    emit(
                        f"WARNING: DAPI focus drifted ({cur_focus:.4f} vs iter 1 {ref_focus:.4f}); "
                        "stopping to avoid compensating focus drift with exposure."
                    )
                    break

                score = float(ev["score"]) if np.isfinite(ev["score"]) else 0.0
                is_sat = bool(summary.get("saturated", False))
                rec = {
                    "iter": it,
                    "acq": str(iter_dir),
                    "specs": [dict(s) for s in specs],
                    "score": score,
                    "secondary_score": ev["secondary_score"],
                    "verdict": ev["verdict"],
                    "feasible": ev["feasible"],
                    "saturated": is_sat,
                    "focus": cur_focus,
                    "snr": {b: summary.get(f"snr_{b}") for b in BASES},
                    "sat": {b: summary.get(f"sat_{b}") for b in BASES},
                    "unmixed": {
                        k: v
                        for k, v in (ev.get("unmixed") or {}).items()
                        if k not in ("noise_contributors", "W_alpha", "M_alpha")
                    },
                    "failures": ev["failures"],
                    "warnings": ev["warnings"],
                    "advice": ev["advice"],
                    "_rank_key": sbs_rank_key(ev),
                }
                iterations.append({k: v for k, v in rec.items() if k != "_rank_key"})
                if best_iter is None or rec["_rank_key"] > best_iter["_rank_key"]:
                    best_iter = rec
                best_clean = {k: v for k, v in best_iter.items() if k != "_rank_key"}
                emit(
                    f"Iteration {it} [{ev['verdict']}]: min_eff_snr={score:.2f} "
                    f"(bottleneck={summary.get('weakest_base')}, "
                    f"cond_W={summary.get('cond_W', 0):.2f}, focus={cur_focus:.4f}, sat={is_sat})",
                    best=best_clean,
                )

                eff = {b: float(summary.get(f"eff_snr_{b}", 0.0)) for b in BASES}
                if (
                    ev["feasible"]
                    and score >= target_snr
                    and (max(eff.values()) / max(score, 1e-6)) <= 2.2
                ):
                    emit(
                        f"Converged! min_eff_snr={score:.2f} >= target {target_snr:.1f} "
                        "(all hard gates passed)."
                    )
                    break
                if it == max_iters:
                    break

                next_specs, notes = propose_next_sbs_specs(
                    specs, ev, target_snr=target_snr, iteration=it, max_exposure_ms=max_exposure_ms
                )
                if not notes:
                    emit("All adjustable channels at bounds; stopping.")
                    break
                for note in notes:
                    emit(f"  {note}")
                specs = next_specs
            else:
                fields, channels = list_phenotype_fields(iter_dir)
                cyto_use = cyto_channel or next((c for c in channels if c != dapi_channel), None)
                f_rows = [
                    evaluate_phenotype_field(
                        load_phenotype_field(iter_dir, w, f, channels),
                        dapi_channel,
                        cyto_use,
                        params,
                    )
                    for w, f in fields
                ]
                ev = evaluate_phenotype_objective(f_rows, channels)
                summary = ev["summary"]
                cur_focus = float(summary.get("focus", np.nan))
                if ref_focus is None and np.isfinite(cur_focus):
                    ref_focus = cur_focus
                elif (
                    ref_focus is not None
                    and np.isfinite(cur_focus)
                    and cur_focus < FOCUS_DRIFT_RATIO * ref_focus
                ):
                    emit(
                        f"WARNING: DAPI focus drifted ({cur_focus:.4f} vs iter 1 {ref_focus:.4f}); "
                        "stopping."
                    )
                    break

                score = float(ev["score"]) if np.isfinite(ev["score"]) else 0.0
                is_sat = bool(summary.get("saturated", False))
                snr = {c: summary[f"snr_{c}"] for c in channels}
                dyn = {c: summary[f"range_used_{c}"] for c in channels}
                sat = {c: summary[f"sat_{c}"] for c in channels}
                rec = {
                    "iter": it,
                    "acq": str(iter_dir),
                    "specs": [dict(s) for s in specs],
                    "score": score,
                    "verdict": ev["verdict"],
                    "feasible": ev["feasible"],
                    "saturated": is_sat,
                    "focus": cur_focus,
                    "snr": snr,
                    "dyn": dyn,
                    "sat": sat,
                    "n_nuclei": int(round(summary["nuclei_per_field"])),
                    "n_cells": int(round(summary["cells_per_field"])),
                    "failures": ev["failures"],
                    "warnings": ev["warnings"],
                    "advice": ev["advice"],
                    "_rank_key": (1 if ev["feasible"] else 0, 0 if is_sat else 1, score),
                }
                iterations.append({k: v for k, v in rec.items() if k != "_rank_key"})
                if best_iter is None or rec["_rank_key"] > best_iter["_rank_key"]:
                    best_iter = rec
                best_clean = {k: v for k, v in best_iter.items() if k != "_rank_key"}
                emit(
                    f"Iteration {it} [{ev['verdict']}]: min_compartment_snr={score:.2f} "
                    f"(nuclei={rec['n_nuclei']}, cells={rec['n_cells']}, sat={is_sat})",
                    best=best_clean,
                )
                if ev["feasible"] and score >= target_snr and not ev["warnings"]:
                    emit(
                        f"Converged! All phenotype channels >= {target_snr:.1f} SNR (no clipping)."
                    )
                    break
                if it == max_iters:
                    break
                any_change = False
                for sp in specs:
                    tag = sp["file_tag"]
                    if tag not in sat:
                        continue
                    if sat[tag] > PHENO_SAT_LIMIT:
                        ne, npw, note = _adjust_exposure_or_power(
                            sp["exposure_ms"],
                            sp["power_pct"],
                            0.5,
                            max_exposure_ms=max_exposure_ms,
                        )
                        sp["exposure_ms"], sp["power_pct"] = ne, npw
                        emit(f"  Cutting saturated {tag}: {note}")
                        any_change = True
                    elif np.isfinite(snr[tag]) and snr[tag] < target_snr:
                        boost = min(max(target_snr / max(snr[tag], 0.5), 1.5), 3.0)
                        ne, npw, note = _adjust_exposure_or_power(
                            sp["exposure_ms"],
                            sp["power_pct"],
                            boost,
                            max_exposure_ms=max_exposure_ms,
                        )
                        if ne != sp["exposure_ms"] or npw != sp["power_pct"]:
                            sp["exposure_ms"], sp["power_pct"] = ne, npw
                            emit(f"  Boosting dim {tag}: {note}")
                            any_change = True
                if not any_change:
                    emit("No further exposure adjustments possible; stopping.")
                    break
    finally:
        # Always return stage to starting position cleanly
        sq.send("move_to", {"x_mm": x0, "y_mm": y0}, timeout=15.0)

    best_clean = {k: v for k, v in best_iter.items() if k != "_rank_key"} if best_iter else None
    emit("Live auto-optimize finished. Saved Squid channel profiles were NOT modified.")
    result = {
        "mode": mode,
        "out_root": str(out_root),
        "fov_coords": fov_coords,
        "iterations": iterations,
        "best": best_clean,
        "logs": logs,
    }
    (out_root / "live_summary.json").write_text(json.dumps(result, indent=2, default=float))
    (out_root / "recommended_settings.txt").write_text(format_recommended_settings(best_clean))
    return result
