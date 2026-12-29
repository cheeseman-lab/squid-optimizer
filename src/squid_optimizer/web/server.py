"""Zero-dependency local Web UI server for Squid SBS + Phenotype auto-optimization."""

import json
import math
import os
import threading
import time
import traceback
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from squid_optimizer import BASES
from squid_optimizer.call import CallParams, segment
from squid_optimizer.check import focus_metric
from squid_optimizer.io import list_fields, load_field, pick_fields
from squid_optimizer.objective import evaluate_sbs_objective, sbs_rank_key
from squid_optimizer.phenotype import (
    SAT_LIMIT as PHENO_SAT_LIMIT,
)
from squid_optimizer.phenotype import (
    advise_phenotype,
    discover_channels,
    evaluate_phenotype_field,
    list_phenotype_fields,
    load_phenotype_field,
)
from squid_optimizer.snr import channel_features
from squid_optimizer.web.live_squid import SquidClient, run_live_optimization
from squid_optimizer.web.visuals import render_phenotype_preview, render_sbs_preview

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_OUT_ROOT = Path(os.environ.get("SQUID_OPTIMIZER_OUT", Path.cwd() / "out")) / "ui_runs"


def _default_bookmarks() -> list[tuple[str, str]]:
    """Build clickable folder bookmarks from env vars and existing home directories."""
    home = Path.home()
    items: list[tuple[str, str]] = []
    data_dir = os.environ.get("SQUID_OPTIMIZER_DATA_DIR")
    if data_dir:
        items.append(("Data", str(Path(data_dir).expanduser())))
    items.extend(
        [
            ("Documents", str(home / "Documents")),
            ("Imaging", str(home / "Desktop" / "Imaging")),
            ("UI Live Runs", str(DEFAULT_OUT_ROOT)),
            ("Desktop", str(home / "Desktop")),
            ("Home", str(home)),
            ("Working Dir", str(Path.cwd())),
        ]
    )
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for label, path in items:
        if path not in seen and Path(path).is_dir():
            seen.add(path)
            out.append((label, path))
    return out


_JOBS: dict[str, dict] = {}
_JOB_STOPS: dict[str, threading.Event] = {}
_JOBS_LOCK = threading.Lock()


def _sanitize(obj):
    """Recursively convert numpy types and NaN/Inf to JSON-safe Python values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _inspect_acq_dir(p: Path) -> dict | None:
    """Quickly detect whether `p` is a Squid acquisition folder (SBS or Phenotype)."""
    img_dir = p / "0" if (p / "0").is_dir() else p
    if not img_dir.is_dir():
        return None
    # Check if there are *_0_*.tiff files directly in img_dir
    try:
        tiffs = list(img_dir.glob("*_0_*.tiff"))
    except PermissionError:
        return None
    if not tiffs:
        return None
    chans = discover_channels(p)
    if not chans:
        return None
    sbs_fields = list_fields(p)
    if sbs_fields:
        return {"kind": "sbs", "n_fields": len(sbs_fields), "channels": chans}
    ph_fields, ph_chans = list_phenotype_fields(p, chans)
    if ph_fields:
        return {"kind": "phenotype", "n_fields": len(ph_fields), "channels": ph_chans}
    return None


def _browse_path(raw_path: str | None) -> dict:
    fallback = os.environ.get("SQUID_OPTIMIZER_DATA_DIR") or str(Path.home() / "Documents")
    p = Path(raw_path or fallback).expanduser()
    if not p.exists() or not p.is_dir():
        p = Path.home() if Path.home().is_dir() else Path.cwd()
    p = p.resolve()
    entries = []
    try:
        children = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
    except PermissionError:
        children = []
    for child in children:
        if child.name.startswith(".") or not child.is_dir():
            continue
        acq_info = _inspect_acq_dir(child)
        entries.append(
            {
                "name": child.name,
                "path": str(child),
                "acq": acq_info,
            }
        )
    here_acq = _inspect_acq_dir(p)
    bmarks = [{"label": lbl, "path": bp} for lbl, bp in _default_bookmarks()]
    return {
        "path": str(p),
        "parent": str(p.parent) if p.parent != p else None,
        "here_acq": here_acq,
        "entries": entries,
        "bookmarks": bmarks,
    }


def _update_job(job_id: str, **updates) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(_sanitize(updates))


def _run_sbs_job(job_id: str, payload: dict) -> None:
    try:
        acqs = payload.get("acqs") or []
        n_fields = int(payload.get("fields", 4))
        nuc_min, nuc_max = payload.get("nuclei_area", [20, 700])
        params = CallParams(nuclei_area_min=int(nuc_min), nuclei_area_max=int(nuc_max))
        results = []
        total_steps = max(len(acqs), 1)

        for idx, acq in enumerate(acqs):
            name = Path(acq).name if Path(acq).name != "0" else Path(acq).parent.name
            _update_job(
                job_id,
                progress=f"Scoring SBS acquisition {idx + 1}/{total_steps}: {name}",
                pct=int(100 * idx / total_steps),
            )
            fields = pick_fields(list_fields(acq), n_fields)
            if not fields:
                raise RuntimeError(f"No complete SBS fields (DAPI + G/T/A/C) found in {acq}")

            valid_fields = []
            preview_b64 = None
            for f_idx, (well, fov) in enumerate(fields):
                _update_job(
                    job_id,
                    progress=f"{name}: field {f_idx + 1}/{len(fields)} ({well}_{fov})",
                )
                data = load_field(acq, well, fov)
                nuc = segment(data[0], params) if preview_b64 is None else None
                feat = channel_features(data, params, nuclei=nuc)
                feat["focus"] = focus_metric(data[0])
                if np.isfinite(feat.get("snr_G", np.nan)):
                    valid_fields.append({"well": well, "fov": fov, **feat})
                    if preview_b64 is None and nuc is not None:
                        preview_b64 = render_sbs_preview(
                            data, nuc, title=f"{name} — {well}_{fov} ({int(nuc.max()):,} nuclei)"
                        )

            if not valid_fields:
                raise RuntimeError(f"No field in {name} segmented >=100 nuclei.")

            ev = evaluate_sbs_objective(valid_fields)
            summary = ev["summary"]
            unmixed = ev.get("unmixed") or {}
            n_nuc_med = int(round(float(summary["nuclei_per_field"])))

            results.append(
                {
                    "name": name,
                    "path": str(acq),
                    "verdict": ev["verdict"],
                    "feasible": ev["feasible"],
                    "failures": ev["failures"],
                    "warnings": ev["warnings"],
                    "fields": len(valid_fields),
                    "nuclei_med": n_nuc_med,
                    "focus": summary.get("focus"),
                    "min_eff_snr": summary.get("min_eff_snr"),
                    "harm_eff_snr": summary.get("harm_eff_snr"),
                    "eff_snr": {b: summary.get(f"eff_snr_{b}") for b in BASES},
                    "raw_snr": {b: summary.get(f"snr_{b}") for b in BASES},
                    "sat": {b: summary.get(f"sat_{b}") for b in BASES},
                    "saturated": summary.get("saturated", False),
                    "bottleneck": summary.get("weakest_base"),
                    "cond_W": summary.get("cond_W"),
                    "noise_contributors": unmixed.get("noise_contributors", {}),
                    "advice": ev["advice"],
                    "preview": preview_b64,
                    "_rank_key": sbs_rank_key(ev),
                }
            )

        results.sort(key=lambda r: r["_rank_key"], reverse=True)
        for r in results:
            r.pop("_rank_key", None)
        _update_job(
            job_id,
            status="done",
            pct=100,
            progress="Done",
            result={
                "kind": "sbs",
                "acquisitions": results,
                "best": results[0]["name"] if results else None,
            },
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="error",
            error=f"{exc}\n{traceback.format_exc()[-400:]}",
        )


def _run_phenotype_job(job_id: str, payload: dict) -> None:
    try:
        acqs = payload.get("acqs") or []
        n_fields = int(payload.get("fields", 4))
        nuc_min, nuc_max = payload.get("nuclei_area", [150, 4000])
        dapi_ch = payload.get("dapi_channel") or "DAPI"
        cyto_ch_req = payload.get("cyto_channel") or None
        params = CallParams(nuclei_area_min=int(nuc_min), nuclei_area_max=int(nuc_max))
        results = []
        total_steps = max(len(acqs), 1)

        for idx, acq in enumerate(acqs):
            name = Path(acq).name if Path(acq).name != "0" else Path(acq).parent.name
            _update_job(
                job_id,
                progress=f"Segmenting Phenotype acquisition {idx + 1}/{total_steps}: {name}",
                pct=int(100 * idx / total_steps),
            )
            all_fields, channels = list_phenotype_fields(acq)
            if not all_fields:
                raise RuntimeError(f"No complete phenotype fields found in {acq}")
            if dapi_ch not in channels:
                raise RuntimeError(f"DAPI channel {dapi_ch!r} not found in {channels}")
            cyto_ch = (
                cyto_ch_req
                if (cyto_ch_req and cyto_ch_req in channels)
                else next((c for c in channels if c != dapi_ch), None)
            )
            fields = pick_fields(all_fields, n_fields)

            f_rows = []
            preview_b64 = None
            for f_idx, (well, fov) in enumerate(fields):
                _update_job(
                    job_id,
                    progress=f"{name}: field {f_idx + 1}/{len(fields)} ({well}_{fov})",
                )
                imgs = load_phenotype_field(acq, well, fov, channels)
                ev = evaluate_phenotype_field(imgs, dapi_ch, cyto_ch, params)
                f_rows.append({"well": well, "fov": fov, **ev})
                if preview_b64 is None:
                    # Re-segment quick preview masks on first field
                    import lib.shared.segment_watershed as _sw
                    from skimage.measure import regionprops

                    if not hasattr(_sw, "regionprops"):
                        _sw.regionprops = regionprops
                    nuc = _sw.segment_nuclei(
                        imgs[dapi_ch],
                        threshold=ev["nuclei_threshold"],
                        area_min=params.nuclei_area_min,
                        area_max=params.nuclei_area_max,
                    )
                    cells = None
                    if cyto_ch and np.isfinite(ev["cell_threshold"]) and int(nuc.max()) >= 50:
                        cells = _sw.segment_cells(
                            imgs[cyto_ch], nuc, threshold=ev["cell_threshold"], add_nuclei=True
                        )
                    title = (
                        f"{name} — {well}_{fov} "
                        f"({ev['n_nuclei']:,} nuclei, {ev['n_cells']:,} cells)"
                    )
                    preview_b64 = render_phenotype_preview(imgs, nuc, cells, dapi_ch, title=title)

            snr = {c: float(np.nanmedian([r[f"snr_{c}"] for r in f_rows])) for c in channels}
            dyn = {c: float(np.nanmedian([r[f"dyn_{c}"] for r in f_rows])) for c in channels}
            sat = {c: float(max(r[f"sat_{c}"] for r in f_rows)) for c in channels}
            shift = {
                c: (
                    float(np.nanmedian([r[f"shift_{c}"] for r in f_rows]))
                    if any(np.isfinite(r[f"shift_{c}"]) for r in f_rows)
                    else float("nan")
                )
                for c in channels
            }
            warns = [w for r in f_rows for w in r["warnings"]]
            tips = advise_phenotype(channels, snr, dyn, sat, shift, warns)
            is_sat = any(v > PHENO_SAT_LIMIT for v in sat.values())
            min_snr = float(np.nanmin(list(snr.values())))

            results.append(
                {
                    "name": name,
                    "path": str(acq),
                    "fields": len(f_rows),
                    "channels": channels,
                    "dapi_channel": dapi_ch,
                    "cyto_channel": cyto_ch,
                    "nuclei_med": int(round(float(np.median([r["n_nuclei"] for r in f_rows])))),
                    "cells_med": int(round(float(np.median([r["n_cells"] for r in f_rows])))),
                    "nuclei_area_med": float(np.median([r["nuclei_area_median"] for r in f_rows])),
                    "focus": float(np.median([r["focus"] for r in f_rows])),
                    "min_snr": min_snr,
                    "snr": snr,
                    "dyn": dyn,
                    "sat": sat,
                    "saturated": is_sat,
                    "seg_warnings": sorted(set(warns)),
                    "advice": tips,
                    "preview": preview_b64,
                }
            )

        results.sort(
            key=lambda r: (
                bool(r["saturated"]),
                len(r["seg_warnings"]),
                -(r["min_snr"] if r["min_snr"] is not None else -1.0),
            )
        )
        _update_job(
            job_id,
            status="done",
            pct=100,
            progress="Done",
            result={
                "kind": "phenotype",
                "acquisitions": results,
                "best": results[0]["name"] if results else None,
            },
        )
    except Exception as exc:
        _update_job(job_id, status="error", error=f"{exc}\n{traceback.format_exc()[-400:]}")


def _run_live_job(job_id: str, payload: dict, stop_event: threading.Event) -> None:
    try:
        mode = payload.get("mode", "sbs")
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_root = DEFAULT_OUT_ROOT / f"live_{mode}_{ts}"
        out_root.mkdir(parents=True, exist_ok=True)
        nuc_area = tuple(int(x) for x in payload.get("nuclei_area", [20, 700]))
        res = run_live_optimization(
            mode=mode,
            out_root=out_root,
            channel_specs=payload["channel_specs"],
            n_fovs=int(payload.get("n_fovs", 4)),
            step_mm=float(payload.get("step_mm", 3.5)),
            max_iters=int(payload.get("max_iters", 3)),
            target_snr=float(payload.get("target_snr", 12.0 if mode == "sbs" else 8.0)),
            nuclei_area=nuc_area,
            dapi_channel=payload.get("dapi_channel", "DAPI"),
            cyto_channel=payload.get("cyto_channel") or None,
            stop_event=stop_event,
            on_update=lambda u: _update_job(
                job_id, live=u, progress=u["logs"][-1] if u.get("logs") else ""
            ),
        )
        _update_job(job_id, status="done", pct=100, progress="Finished", result=res)
    except Exception as exc:
        _update_job(job_id, status="error", error=f"{exc}\n{traceback.format_exc()[-400:]}")


def _spawn_job(kind: str, target, payload: dict) -> str:
    job_id = uuid.uuid4().hex[:10]
    stop_ev = threading.Event()
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "id": job_id,
            "kind": kind,
            "status": "running",
            "pct": 0,
            "progress": "Starting...",
            "result": None,
            "live": None,
            "error": None,
            "created": time.time(),
        }
        _JOB_STOPS[job_id] = stop_ev
    args = (job_id, payload, stop_ev) if kind == "live" else (job_id, payload)
    t = threading.Thread(target=target, args=args, daemon=True)
    t.start()
    return job_id


class OptimizerHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the static Web UI and JSON optimization API."""

    def log_message(self, fmt, *args):
        """Suppress per-request HTTP logs unless SQUID_UI_DEBUG is set."""
        if os.environ.get("SQUID_UI_DEBUG"):
            super().log_message(fmt, *args)

    def _send_json(self, data: dict, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(_sanitize(data)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ext_map = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
            ".png": "image/png",
        }
        ctype = ext_map.get(path.suffix.lower(), "application/octet-stream")
        raw = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_GET(self):
        """Handle static UI files and JSON read endpoints."""
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/" or path == "/index.html":
            return self._send_file(STATIC_DIR / "index.html")
        if path.startswith("/static/"):
            rel = path[len("/static/") :]
            target = (STATIC_DIR / rel).resolve()
            if STATIC_DIR.resolve() not in target.parents and target != STATIC_DIR.resolve():
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            return self._send_file(target)
        if path == "/api/health":
            return self._send_json({"ok": True})
        if path == "/api/browse":
            q = parse_qs(parsed.query)
            raw_p = q.get("path", [None])[0]
            return self._send_json(_browse_path(raw_p))
        if path == "/api/squid/status":
            return self._send_json(SquidClient().get_full_status())
        if path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/") :]
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
            if not job:
                return self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
            return self._send_json(job)
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        """Handle asynchronous analysis and live Squid optimization endpoints."""
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            payload = self._read_json()
        except Exception as exc:
            return self._send_json({"error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)

        if path == "/api/analyze/sbs":
            if not payload.get("acqs"):
                return self._send_json(
                    {"error": "Select at least one SBS folder"}, HTTPStatus.BAD_REQUEST
                )
            jid = _spawn_job("sbs", _run_sbs_job, payload)
            return self._send_json({"job_id": jid})
        if path == "/api/analyze/phenotype":
            if not payload.get("acqs"):
                return self._send_json(
                    {"error": "Select at least one Phenotype folder"}, HTTPStatus.BAD_REQUEST
                )
            jid = _spawn_job("phenotype", _run_phenotype_job, payload)
            return self._send_json({"job_id": jid})
        if path == "/api/squid/live-optimize":
            if not payload.get("channel_specs"):
                return self._send_json({"error": "channel_specs required"}, HTTPStatus.BAD_REQUEST)
            jid = _spawn_job("live", _run_live_job, payload)
            return self._send_json({"job_id": jid})
        if path.startswith("/api/squid/stop/"):
            jid = path[len("/api/squid/stop/") :]
            with _JOBS_LOCK:
                ev = _JOB_STOPS.get(jid)
            if ev:
                ev.set()
                return self._send_json({"stopped": True})
            return self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
        self.send_error(HTTPStatus.NOT_FOUND)


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    """Start the Squid Optimizer local web UI server."""
    server = ThreadingHTTPServer((host, port), OptimizerHandler)
    url = f"http://{host}:{port}"
    print(f"Squid Optical Optimizer UI running at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Squid Optical Optimizer UI.", flush=True)
    finally:
        server.server_close()
