"""Zero-dependency hillclimbing loop for Squid imaging settings.

Built directly on top of the locked `objective.py` evaluator (`sbs_v1` / `phenotype_v1`):
  - Append-only trial ledger (`trials.jsonl`), `best.json`, and `summary.md` (zero deletions,
    automatically resumable if interrupted).
  - Hard bounds per channel (default 150 ms software-trigger floor to 1000 ms exposure, 10-100%
    laser power).
  - Periodic reference re-imaging every `ref_interval` trials to track focus/bleaching drift and
    quantify the repeat noise bar.
  - Zero external search dependencies (pure numpy): combines physics-informed warm-start proposals
    with adaptive multi-scale coordinate pattern search around the incumbent best feasible point.
  - Plugs cleanly into either live Squid (`SquidLiveEvaluator`) or offline/mock evaluators for
    rehearsal and automated testing.
"""

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from squid_optimizer import BASES
from squid_optimizer.call import CallParams
from squid_optimizer.check import focus_metric
from squid_optimizer.io import list_fields, load_field
from squid_optimizer.objective import (
    SBSGates,
    evaluate_phenotype_objective,
    evaluate_sbs_objective,
    sbs_rank_key,
)
from squid_optimizer.phenotype import (
    evaluate_phenotype_field,
    list_phenotype_fields,
    load_phenotype_field,
)
from squid_optimizer.snr import channel_features
from squid_optimizer.web.live_squid import (
    EXPOSURE_FLOOR_MS,
    FOCUS_DRIFT_RATIO,
    MAX_EXPOSURE_MS,
    MIN_POWER_PCT,
    SBS_FILE_MAP,
    SquidClient,
    _grid_positions,
    _preflight_dapi,
    format_recommended_settings,
    propose_next_sbs_specs,
)


@dataclass(frozen=True)
class HillclimbConfig:
    """Locked configuration for a Squid settings hillclimb run."""

    mode: str = "sbs"
    max_trials: int = 12
    ref_interval: int = 4  # re-measure baseline every N candidate trials to track drift/noise
    target_snr: float = 15.0
    min_exposure_ms: float = EXPOSURE_FLOOR_MS
    max_exposure_ms: float = MAX_EXPOSURE_MS
    min_power_pct: float = MIN_POWER_PCT
    max_power_pct: float = 100.0
    initial_step_ratio: float = 1.5  # multiplicative step on exposure/power during pattern search
    min_step_ratio: float = 1.12
    seed: int = 42


def _clamp_specs(
    specs: list[dict[str, Any]],
    cfg: HillclimbConfig,
    tunable_tags: set[str],
) -> list[dict[str, Any]]:
    """Snap tunable channels onto clean integer values inside hardware bounds."""
    out = []
    for s in specs:
        c = dict(s)
        if c["file_tag"] in tunable_tags:
            c["exposure_ms"] = float(
                round(min(max(float(c["exposure_ms"]), cfg.min_exposure_ms), cfg.max_exposure_ms))
            )
            c["power_pct"] = float(
                round(min(max(float(c["power_pct"]), cfg.min_power_pct), cfg.max_power_pct))
            )
        out.append(c)
    return out


def _specs_signature(specs: list[dict[str, Any]], tunable_tags: set[str]) -> tuple:
    """Hashable canonical key of tunable channel settings to avoid duplicate evaluations."""
    return tuple(
        (s["file_tag"], round(float(s["exposure_ms"])), round(float(s["power_pct"])))
        for s in specs
        if s["file_tag"] in tunable_tags
    )


def _rank_trial(trial: dict, mode: str) -> tuple:
    """Deterministic sort key (higher is better) consistent with `objective.py`."""
    ev = trial["evaluation"]
    if mode == "sbs":
        return sbs_rank_key(ev)
    score = ev.get("score", float("nan"))
    return (
        1 if ev.get("feasible") else 0,
        0 if ev.get("summary", {}).get("saturated") else 1,
        score if np.isfinite(score) else -1e9,
    )


def _perturb_channel(
    base_specs: list[dict[str, Any]],
    tag: str,
    factor: float,
    cfg: HillclimbConfig,
    tunable_tags: set[str],
) -> list[dict[str, Any]]:
    """Return a copy of `base_specs` scaling channel `tag` exposure (or power near floor)."""
    out = [dict(s) for s in base_specs]
    for s in out:
        if s["file_tag"] != tag:
            continue
        exp = float(s["exposure_ms"])
        pwr = float(s["power_pct"])
        if factor < 1.0:
            if exp > cfg.min_exposure_ms * 1.1:
                s["exposure_ms"] = max(cfg.min_exposure_ms, round(exp * factor))
            else:
                s["power_pct"] = max(cfg.min_power_pct, round(pwr * factor))
        else:
            if pwr < 90.0:
                new_pwr = min(cfg.max_power_pct, round(pwr * factor))
                rem = factor / (new_pwr / max(pwr, 1.0))
                s["power_pct"] = new_pwr
                if rem > 1.05:
                    s["exposure_ms"] = min(
                        cfg.max_exposure_ms, round(max(exp, cfg.min_exposure_ms) * rem)
                    )
            else:
                s["exposure_ms"] = min(
                    cfg.max_exposure_ms, round(max(exp, cfg.min_exposure_ms) * factor)
                )
    return _clamp_specs(out, cfg, tunable_tags)


def _propose_candidate(
    incumbent: dict,
    seen: set[tuple],
    cfg: HillclimbConfig,
    tunable_tags: list[str],
    step_ratio: float,
    iteration: int,
) -> tuple[list[dict[str, Any]] | None, str, float]:
    """Generate the next untested candidate around `incumbent` via physics + pattern search."""
    tag_set = set(tunable_tags)
    base_specs = incumbent["specs"]
    ev = incumbent["evaluation"]

    # 1. Physics-guided proposal first (fastest progress when bottleneck or clipping is obvious)
    if cfg.mode == "sbs":
        phys_specs, notes = propose_next_sbs_specs(
            base_specs,
            ev,
            target_snr=cfg.target_snr,
            iteration=iteration,
            max_exposure_ms=cfg.max_exposure_ms,
        )
        phys_specs = _clamp_specs(phys_specs, cfg, tag_set)
        if notes and _specs_signature(phys_specs, tag_set) not in seen:
            return phys_specs, f"physics: {'; '.join(notes)}", step_ratio

    # 2. Coordinate pattern search prioritizing the weakest/bottleneck channel first
    summary = ev.get("summary", {})
    if cfg.mode == "sbs":
        weak_base = summary.get("weakest_base")
        weak_tag = SBS_FILE_MAP.get(weak_base) if weak_base else None
    else:
        snrs = {t: summary.get(f"snr_{t}", float("inf")) for t in tunable_tags}
        weak_tag = min(snrs, key=snrs.get) if snrs else None

    ordered_tags = list(tunable_tags)
    if weak_tag in ordered_tags:
        ordered_tags.remove(weak_tag)
        ordered_tags.insert(0, weak_tag)

    ratio = step_ratio
    while ratio >= cfg.min_step_ratio - 1e-6:
        for tag in ordered_tags:
            for direction, factor in (("up", ratio), ("down", 1.0 / ratio)):
                cand = _perturb_channel(base_specs, tag, factor, cfg, tag_set)
                sig = _specs_signature(cand, tag_set)
                if sig not in seen:
                    return cand, f"pattern {tag} {direction} (x{factor:.2f})", ratio
        ratio = math.sqrt(ratio)
        if ratio < cfg.min_step_ratio:
            break

    return None, "exhausted neighborhood", ratio


def _write_summary_md(
    out_dir: Path,
    cfg: HillclimbConfig,
    trials: list[dict],
    best: dict | None,
    ref_scores: list[float],
) -> None:
    """Write a crisp Markdown summary of the hillclimb trajectory and repeat noise bar."""
    noise_bar = float(np.std(ref_scores, ddof=1)) if len(ref_scores) >= 2 else float("nan")
    lines = [
        f"# Squid Hillclimb Summary (`{cfg.mode}`)",
        "",
        f"- **Trials completed:** {len(trials)} (budget {cfg.max_trials})",
        f"- **Reference repeats:** {len(ref_scores)}"
        + (f" (std = {noise_bar:.3f})" if np.isfinite(noise_bar) else ""),
        f"- **Best trial:** #{best['trial']} (score={best['score']:.2f}, verdict={best['verdict']})"
        if best
        else "- **Best trial:** none",
        "",
        "| Trial | Kind | Verdict | Feasible | Score | Reason | Settings |",
        "|---:|---|---|---|---:|---|---|",
    ]
    for t in trials:
        s_txt = ", ".join(
            f"{sp['file_tag']}={sp['exposure_ms']:.0f}ms/{sp['power_pct']:.0f}%"
            for sp in t["specs"]
            if sp["file_tag"] != "DAPI"
        )
        lines.append(
            f"| {t['trial']} | {t['kind']} | {t['verdict']} | {t['feasible']} | "
            f"{t['score']:.2f} | {t['reason']} | {s_txt} |"
        )
    if best:
        lines.extend(["", "```text", format_recommended_settings(best).strip(), "```"])
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


class SquidLiveEvaluator:
    """Locked live-hardware evaluator for `run_hillclimb`, driving Squid via `SquidClient`."""

    def __init__(
        self,
        out_dir: Path,
        mode: str = "sbs",
        n_fovs: int = 4,
        step_mm: float = 2.0,
        positions: list[tuple[float, float]] | None = None,
        nuclei_area: tuple[int, int] = (20, 700),
        dapi_channel: str = "DAPI",
        cyto_channel: str | None = None,
        client: SquidClient | None = None,
    ):
        """Initialize fixed-FOV live evaluator (does not move stage until `prepare` is called)."""
        self.out_dir = Path(out_dir)
        self.mode = mode
        self.n_fovs = n_fovs
        self.step_mm = step_mm
        self.positions = list(positions) if positions else None
        self.params = CallParams(nuclei_area_min=nuclei_area[0], nuclei_area_max=nuclei_area[1])
        self.dapi_channel = dapi_channel
        self.cyto_channel = cyto_channel
        self.client = client or SquidClient()
        self.start_xy: tuple[float, float] | None = None
        self.fov_coords: list[tuple[float, float]] = []
        self.ref_focus: float | None = None
        self.gates = SBSGates()

    def prepare(self, initial_specs: list[dict[str, Any]]) -> None:
        """Verify Squid connection, lock FOV coordinates, and run FOV-0 DAPI preflight."""
        st = self.client.get_full_status()
        if not st["connected"]:
            raise RuntimeError(st["error"] or "Squid TCP server not connected")
        if not st["python_exec_enabled"]:
            raise RuntimeError("Enable Settings -> Enable MCP Python Exec in Squid GUI first.")
        pos = st["position"]
        self.start_xy = (float(pos["x_mm"]), float(pos["y_mm"]))
        self.fov_coords = (
            self.positions
            if self.positions
            else _grid_positions(self.start_xy[0], self.start_xy[1], self.n_fovs, self.step_mm)
        )
        _preflight_dapi(
            self.client,
            self.out_dir,
            self.fov_coords[0],
            initial_specs,
            self.dapi_channel,
            self.params,
            self.gates,
        )

    def cleanup(self) -> None:
        """Return stage to starting position cleanly."""
        if self.start_xy is not None:
            self.client.send(
                "move_to", {"x_mm": self.start_xy[0], "y_mm": self.start_xy[1]}, timeout=15.0
            )

    def __call__(self, trial_idx: int, specs: list[dict[str, Any]]) -> dict:
        """Acquire all locked FOVs at `specs` and score with the locked `objective.py` contract."""
        trial_dir = self.out_dir / f"trial_{trial_idx:03d}"
        for idx, (fx, fy) in enumerate(self.fov_coords):
            resp = self.client.snap_fov_channels(trial_dir, "A1", idx, fx, fy, specs)
            if not resp.get("success"):
                raise RuntimeError(
                    f"Snap failed at trial {trial_idx} FOV {idx}: {resp.get('error')}"
                )

        if self.mode == "sbs":
            fields = list_fields(trial_dir)
            f_dicts = []
            for w, f in fields:
                data = load_field(trial_dir, w, f)
                feat = channel_features(data, self.params)
                feat["focus"] = focus_metric(data[0])
                f_dicts.append({"well": w, "fov": f, **feat})
            ev = evaluate_sbs_objective(f_dicts, gates=self.gates)
        else:
            fields, channels = list_phenotype_fields(trial_dir)
            cyto = self.cyto_channel or next((c for c in channels if c != self.dapi_channel), None)
            f_rows = [
                evaluate_phenotype_field(
                    load_phenotype_field(trial_dir, w, f, channels),
                    self.dapi_channel,
                    cyto,
                    self.params,
                )
                for w, f in fields
            ]
            ev = evaluate_phenotype_objective(f_rows, channels)

        cur_focus = float(ev["summary"].get("focus", np.nan))
        if self.ref_focus is None and np.isfinite(cur_focus):
            self.ref_focus = cur_focus
        elif (
            self.ref_focus is not None
            and np.isfinite(cur_focus)
            and cur_focus < FOCUS_DRIFT_RATIO * self.ref_focus
        ):
            ev = dict(ev)
            ev["feasible"] = False
            ev["verdict"] = "FAIL"
            ev["failures"] = list(ev.get("failures", [])) + [
                f"DAPI focus drifted ({cur_focus:.4f} < {FOCUS_DRIFT_RATIO:.0%} "
                f"of start {self.ref_focus:.4f})"
            ]
        return ev


def run_hillclimb(
    out_dir: Path,
    initial_specs: list[dict[str, Any]],
    evaluator: Callable[[int, list[dict[str, Any]]], dict],
    config: HillclimbConfig = HillclimbConfig(),
    tunable_tags: list[str] | None = None,
    on_trial: Callable[[dict], None] | None = None,
) -> dict:
    """Run (or resume) a zero-dependency hillclimb over channel settings.

    `evaluator(trial_idx, specs)` must return an `objective.py` evaluation dict containing
    `score`, `feasible`, `verdict`, `summary`, `failures`, `warnings`, and (for SBS) `unmixed`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "trials.jsonl"

    if tunable_tags is None:
        if config.mode == "sbs":
            tunable_tags = [SBS_FILE_MAP[b] for b in BASES]
        else:
            tunable_tags = [s["file_tag"] for s in initial_specs]
    tag_set = set(tunable_tags)

    # Load existing append-only ledger for resumability
    trials: list[dict] = []
    if ledger_path.is_file():
        for line in ledger_path.read_text().splitlines():
            if line.strip():
                trials.append(json.loads(line))

    seen: set[tuple] = {
        _specs_signature(t["specs"], tag_set) for t in trials if t.get("kind") != "reference"
    }
    ref_specs = _clamp_specs([dict(s) for s in initial_specs], config, tag_set)
    ref_scores = [
        t["score"] for t in trials if t.get("kind") == "reference" and np.isfinite(t["score"])
    ]

    best: dict | None = None
    for t in trials:
        if best is None or _rank_trial(t, config.mode) > _rank_trial(best, config.mode):
            best = t

    step_ratio = config.initial_step_ratio
    cand_since_ref = sum(1 for t in trials if t.get("kind") == "candidate")

    def record(kind: str, specs: list[dict[str, Any]], reason: str, ev: dict) -> dict:
        nonlocal best
        score = float(ev.get("score", np.nan))
        # Strip heavy matrices before writing JSONL
        clean_ev = {k: v for k, v in ev.items() if k not in ("gates",)}
        if isinstance(clean_ev.get("unmixed"), dict):
            clean_ev["unmixed"] = {
                k: v for k, v in clean_ev["unmixed"].items() if k not in ("W_alpha", "M_alpha")
            }
        rec = {
            "trial": len(trials) + 1,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "kind": kind,
            "reason": reason,
            "specs": specs,
            "score": score if np.isfinite(score) else 0.0,
            "verdict": ev.get("verdict", "FAIL"),
            "feasible": bool(ev.get("feasible", False)),
            "evaluation": clean_ev,
        }
        trials.append(rec)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        if kind == "reference" and np.isfinite(score):
            ref_scores.append(score)
        if best is None or _rank_trial(rec, config.mode) > _rank_trial(best, config.mode):
            best = rec
            (out_dir / "best.json").write_text(json.dumps(best, indent=2, default=float))
        if on_trial:
            on_trial(rec)
        return rec

    # Trial 1: evaluate baseline reference if ledger is empty
    if not trials:
        ev0 = evaluator(1, ref_specs)
        seen.add(_specs_signature(ref_specs, tag_set))
        record("reference", ref_specs, "baseline reference", ev0)

    while len(trials) < config.max_trials:
        # Periodic reference repeat to monitor focus drift & repeat noise bar
        if (
            config.ref_interval > 0
            and cand_since_ref > 0
            and cand_since_ref % config.ref_interval == 0
            and trials[-1]["kind"] != "reference"
        ):
            ev_ref = evaluator(len(trials) + 1, ref_specs)
            record("reference", ref_specs, "periodic drift/noise check", ev_ref)
            if len(trials) >= config.max_trials:
                break

        assert best is not None
        cand_specs, reason, step_ratio = _propose_candidate(
            best,
            seen,
            config,
            tunable_tags,
            step_ratio=step_ratio,
            iteration=len(trials),
        )
        if cand_specs is None:
            break
        seen.add(_specs_signature(cand_specs, tag_set))
        ev_cand = evaluator(len(trials) + 1, cand_specs)
        prev_best_key = _rank_trial(best, config.mode)
        rec = record("candidate", cand_specs, reason, ev_cand)
        cand_since_ref += 1

        # Shrink step if no improvement after exploring; keep momentum when improving
        if _rank_trial(rec, config.mode) <= prev_best_key:
            step_ratio = max(config.min_step_ratio, math.sqrt(step_ratio))

        if rec["feasible"] and rec["score"] >= config.target_snr:
            break

    _write_summary_md(out_dir, config, trials, best, ref_scores)
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    (out_dir / "recommended_settings.txt").write_text(format_recommended_settings(best))
    return {
        "config": asdict(config),
        "n_trials": len(trials),
        "ref_scores": ref_scores,
        "ref_noise_std": float(np.std(ref_scores, ddof=1)) if len(ref_scores) >= 2 else None,
        "best": best,
        "out_dir": str(out_dir),
    }
