"""Direct TCP bridge to Squid's MicroscopeControlServer (127.0.0.1:5050) and live auto-optimizer.

Uses the verified `live_controller.set_microscope_mode(cfg)` path via `python_exec` so candidate
settings actually take effect without mutating saved Squid channel profiles. Respects the ~150 ms
software-trigger floor (reducing laser power instead of exposure when a channel clips below 160 ms).
"""

import json
import math
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from squid_sbs_score import BASES
from squid_sbs_score.call import CallParams
from squid_sbs_score.io import list_fields, load_field
from squid_sbs_score.phenotype import (
    SAT_LIMIT as PHENO_SAT_LIMIT,
)
from squid_sbs_score.phenotype import (
    advise_phenotype,
    evaluate_phenotype_field,
    list_phenotype_fields,
    load_phenotype_field,
)
from squid_sbs_score.snr import (
    SAT_LIMIT as SBS_SAT_LIMIT,
)
from squid_sbs_score.snr import (
    advise as advise_sbs,
)
from squid_sbs_score.snr import (
    channel_features,
    unmixed_metrics,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5050
MAX_BUFFER_SIZE = 10 * 1024 * 1024
EXPOSURE_FLOOR_MS = 150.0  # software-trigger camera floor verified on this Squid
MAX_EXPOSURE_MS = 1000.0
MIN_POWER_PCT = 10.0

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
                "error": "Squid GUI TCP server (127.0.0.1:5050) is not reachable.",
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

        channel_specs entries: {"name": "MiSeq C", "file_tag": "MiSeq_C",
                                "exposure_ms": 500.0, "power_pct": 90.0, "gain": 10.0}
        """
        (save_dir / "0").mkdir(parents=True, exist_ok=True)
        # Keep flat loops (python_exec scoping rule) and always restore DAPI + turn off illumination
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
            "finally:\n"
            "    live_controller.turn_off_illumination()\n"
            "    dapi_cfg = live_controller.get_channel_by_name(obj, 'DAPI')\n"
            "    if dapi_cfg is not None:\n"
            "        live_controller.set_microscope_mode(dapi_cfg)\n"
            "result = {'saved': saved}\n"
        )
        return self.python_exec(code, timeout=40.0)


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
    exp_ms: float, power_pct: float, factor: float
) -> tuple[float, float, str]:
    """Scale signal by `factor`, respecting the 150 ms software-trigger floor and 1000 ms cap."""
    if factor < 1.0:
        # Dimming: if above floor, drop exposure down toward floor; if at/below floor, cut power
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
    else:
        # Brightening: raise power up to 100% first if low, then exposure up to MAX_EXPOSURE_MS
        new_pwr = power_pct
        rem = factor
        if power_pct < 90.0:
            new_pwr = min(100.0, round(power_pct * rem, 0))
            rem = factor / (new_pwr / max(power_pct, 1.0))
        eff_start = max(exp_ms, EXPOSURE_FLOOR_MS)
        new_exp = min(MAX_EXPOSURE_MS, round(eff_start * rem, 0))
        return (
            float(new_exp),
            float(new_pwr),
            f"{exp_ms:.0f}ms/{power_pct:.0f}% -> {new_exp:.0f}ms/{new_pwr:.0f}%",
        )


def run_live_optimization(
    mode: str,
    out_root: Path,
    channel_specs: list[dict[str, Any]],
    n_fovs: int = 4,
    step_mm: float = 3.5,
    max_iters: int = 3,
    target_snr: float = 12.0,
    nuclei_area: tuple[int, int] = (20, 700),
    dapi_channel: str = "DAPI",
    cyto_channel: str | None = None,
    stop_event: threading.Event | None = None,
    on_update: Callable[[dict], None] | None = None,
    client: SquidClient | None = None,
) -> dict:
    """Iterative live auto-optimization on fixed FOVs (never modifies saved channel profiles)."""
    sq = client or SquidClient()
    stop_event = stop_event or threading.Event()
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
    fov_coords = _grid_positions(x0, y0, n_fovs, step_mm)
    emit(
        f"Connected ({st['objective']}); locking {len(fov_coords)} fixed FOVs around "
        f"({x0:.2f}, {y0:.2f}) mm with {step_mm:.1f} mm spacing."
    )

    specs = [dict(s) for s in channel_specs]
    params = CallParams(nuclei_area_min=nuclei_area[0], nuclei_area_max=nuclei_area[1])
    best_iter = None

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
            f_dicts = [channel_features(load_field(iter_dir, w, f), params) for w, f in fields]
            valid = [d for d in f_dicts if np.isfinite(d.get("snr_G", np.nan))]
            if not valid:
                raise RuntimeError(
                    "No FOV segmented enough nuclei (>=100). Check DAPI focus/exposure."
                )
            snr = {b: float(np.median([d[f"snr_{b}"] for d in valid])) for b in BASES}
            noise = {b: float(np.median([d[f"noise_{b}"] for d in valid])) for b in BASES}
            sat = {b: float(max(d[f"sat_{b}"] for d in valid)) for b in BASES}
            unmixed = unmixed_metrics([d.get("bright_spots") for d in valid], noise)
            tips = advise_sbs(snr, sat, unmixed)
            is_sat = any(v > SBS_SAT_LIMIT for v in sat.values())
            score = float(unmixed.get("min_eff_snr", 0.0))
            rec = {
                "iter": it,
                "acq": str(iter_dir),
                "specs": [dict(s) for s in specs],
                "score": score,
                "saturated": is_sat,
                "snr": snr,
                "sat": sat,
                "unmixed": {k: v for k, v in unmixed.items() if k != "noise_contributors"},
                "advice": tips,
            }
            iterations.append(rec)
            if best_iter is None or (
                (not is_sat and best_iter["saturated"])
                or (is_sat == best_iter["saturated"] and score > best_iter["score"])
            ):
                best_iter = rec
            emit(
                f"Iteration {it} result: min_eff_snr={score:.2f} "
                f"(bottleneck={unmixed.get('bottleneck')}, "
                f"cond_W={unmixed.get('cond_W', 0):.2f}, sat={is_sat})",
                best=best_iter,
            )

            # Convergence check
            eff = {b: unmixed.get(f"eff_snr_{b}", 0.0) for b in BASES}
            if not is_sat and score >= target_snr and (max(eff.values()) / max(score, 1e-6)) <= 2.2:
                emit(
                    f"Converged! min_eff_snr={score:.2f} >= target {target_snr:.1f} (no clipping)."
                )
                break
            if it == max_iters:
                break

            # Propose next iteration settings
            spec_by_base = {
                b: next((s for s in specs if s["file_tag"] == SBS_FILE_MAP[b]), None) for b in BASES
            }
            changed = False
            for b in BASES:
                sp = spec_by_base[b]
                if sp and sat[b] > SBS_SAT_LIMIT:
                    ne, npw, note = _adjust_exposure_or_power(
                        sp["exposure_ms"], sp["power_pct"], 0.55
                    )
                    sp["exposure_ms"], sp["power_pct"] = ne, npw
                    emit(f"  Adjusting {b} (saturated): {note}")
                    changed = True
            if not changed:
                weak = unmixed.get("bottleneck") or min(BASES, key=lambda b: snr[b])
                contrib = unmixed.get("noise_contributors", {}).get(weak, {})
                src = max(contrib, key=contrib.get) if contrib else weak
                sp = spec_by_base.get(src)
                if sp:
                    med_eff = float(np.median(list(eff.values())))
                    boost = min(max(max(target_snr, med_eff) / max(score, 1.0), 1.4), 2.5)
                    ne, npw, note = _adjust_exposure_or_power(
                        sp["exposure_ms"], sp["power_pct"], boost
                    )
                    if ne == sp["exposure_ms"] and npw == sp["power_pct"]:
                        emit(
                            f"  {src} is already at max exposure/power "
                            f"({ne:.0f}ms/{npw:.0f}%); stopping."
                        )
                        break
                    sp["exposure_ms"], sp["power_pct"] = ne, npw
                    emit(f"  Boosting bottleneck {weak} via raw {src}: {note}")
        else:
            # Phenotype mode
            fields, channels = list_phenotype_fields(iter_dir)
            cyto_use = cyto_channel or next((c for c in channels if c != dapi_channel), None)
            f_rows = [
                evaluate_phenotype_field(
                    load_phenotype_field(iter_dir, w, f, channels), dapi_channel, cyto_use, params
                )
                for w, f in fields
            ]
            snr = {c: float(np.median([r[f"snr_{c}"] for r in f_rows])) for c in channels}
            dyn = {c: float(np.median([r[f"dyn_{c}"] for r in f_rows])) for c in channels}
            sat = {c: float(max(r[f"sat_{c}"] for r in f_rows)) for c in channels}
            shift = {c: float(np.nanmedian([r[f"shift_{c}"] for r in f_rows])) for c in channels}
            warns = [w for r in f_rows for w in r["warnings"]]
            tips = advise_phenotype(channels, snr, dyn, sat, shift, warns)
            is_sat = any(v > PHENO_SAT_LIMIT for v in sat.values())
            score = float(np.nanmin(list(snr.values())))
            rec = {
                "iter": it,
                "acq": str(iter_dir),
                "specs": [dict(s) for s in specs],
                "score": score,
                "saturated": is_sat,
                "snr": snr,
                "dyn": dyn,
                "sat": sat,
                "n_nuclei": int(round(np.median([r["n_nuclei"] for r in f_rows]))),
                "n_cells": int(round(np.median([r["n_cells"] for r in f_rows]))),
                "advice": tips,
            }
            iterations.append(rec)
            if best_iter is None or (
                (not is_sat and best_iter["saturated"])
                or (is_sat == best_iter["saturated"] and score > best_iter["score"])
            ):
                best_iter = rec
            emit(
                f"Iteration {it} result: min_compartment_snr={score:.2f} "
                f"(nuclei={rec['n_nuclei']}, cells={rec['n_cells']}, sat={is_sat})",
                best=best_iter,
            )
            if not is_sat and score >= target_snr and not warns:
                emit(f"Converged! All phenotype channels >= {target_snr:.1f} SNR with no clipping.")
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
                        sp["exposure_ms"], sp["power_pct"], 0.5
                    )
                    sp["exposure_ms"], sp["power_pct"] = ne, npw
                    emit(f"  Cutting saturated {tag}: {note}")
                    any_change = True
                elif np.isfinite(snr[tag]) and snr[tag] < target_snr:
                    boost = min(max(target_snr / max(snr[tag], 0.5), 1.5), 3.0)
                    ne, npw, note = _adjust_exposure_or_power(
                        sp["exposure_ms"], sp["power_pct"], boost
                    )
                    if ne != sp["exposure_ms"] or npw != sp["power_pct"]:
                        sp["exposure_ms"], sp["power_pct"] = ne, npw
                        emit(f"  Boosting dim {tag}: {note}")
                        any_change = True
            if not any_change:
                emit("No further exposure adjustments possible; stopping.")
                break

    # Return stage to starting position cleanly
    sq.send("move_to", {"x_mm": x0, "y_mm": y0}, timeout=15.0)
    emit("Live auto-optimize finished. Saved Squid channel profiles were NOT modified.")
    return {"mode": mode, "iterations": iterations, "best": best_iter, "logs": logs}
