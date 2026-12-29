"""One-round report on an existing Squid acquisition: calibrated PASS / WARN / FAIL QC.

`report` samples central fields of an acquisition folder and answers without ground truth:

- SBS round (DAPI + MiSeq G/T/A/C): nuclei/field, focus, candidate spots & called reads per
  nucleus, fraction of nuclei with a read, within-nucleus concordance (kappa), called base mix,
  raw & post-unmixing per-base SNR, crosstalk conditioning `cond(W)`, saturation, and verdict.
- Phenotype round (any other channel set, z-stacks max-projected): nuclei/cells per field,
  nucleus area, focus, saturation, dynamic range, compartment contrast per channel, and verdict.

Reads the objective from `acquisition parameters.json` when present and scales nucleus area limits
automatically from 4x defaults.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from squid_optimizer import BASES, CHANNELS
from squid_optimizer.objective import (
    evaluate_phenotype_objective,
    evaluate_sbs_objective,
)

# nucleus area limits in pixels at 4x (0.94 um per pixel); scaled by (magnification / 4) ** 2
AREA_4X = (20, 700)
THRESHOLD_PEAKS = 200.0  # standard brieflow threshold_peaks for 4x Squid SBS


def acquisition_info(acq: str | Path) -> dict:
    """Objective magnification and pixel size from `acquisition parameters.json`, if present."""
    for folder in (Path(acq), Path(acq).parent):
        f = folder / "acquisition parameters.json"
        if f.exists():
            p = json.loads(f.read_text())
            mag = float(p.get("objective", {}).get("magnification", 0) or 0)
            px = float(p.get("sensor_pixel_size_um", 0) or 0)
            return {
                "objective": p.get("objective", {}).get("name"),
                "magnification": mag or None,
                "pixel_um": px / mag if mag and px else None,
                "nz": p.get("Nz"),
            }
    return {"objective": None, "magnification": None, "pixel_um": None, "nz": None}


def nuclei_area_limits(magnification: float | None) -> tuple[int, int]:
    """Nucleus area limits in pixels for an objective, scaled from the 4x values."""
    scale = ((magnification or 4.0) / 4.0) ** 2
    return int(round(AREA_4X[0] * scale)), int(round(AREA_4X[1] * scale))


def detect_kind(acq: str | Path) -> str:
    """`sbs` if the folder has the five SBS channels, else `phenotype`."""
    from squid_optimizer.phenotype import discover_channels

    return "sbs" if set(CHANNELS) <= set(discover_channels(acq)) else "phenotype"


def sbs_field(data: np.ndarray, params, threshold_peaks: float = THRESHOLD_PEAKS) -> dict:
    """Spots, called reads, concordance, and channel SNR for one (5, I, J) field."""
    from squid_optimizer.call import call, detect_spots, segment, spot_saturation
    from squid_optimizer.check import focus_metric
    from squid_optimizer.score import nucleus_concordance
    from squid_optimizer.snr import channel_features

    nuclei = segment(data[0], params)
    n = int(nuclei.max())
    areas = np.bincount(nuclei.ravel())[1:] if n else np.array([0])
    out = {
        "n_nuclei": n,
        "nuclei_area_median": float(np.median(areas)),
        "focus": focus_metric(data[0]),
    }
    if n < 100:
        return out
    bases, peaks = detect_spots(data, nuclei, "X1", 0, params)
    spots = bases.drop_duplicates("read")[["read", "i", "j"]]
    pk = peaks[spots["i"].to_numpy(), spots["j"].to_numpy()]
    out["candidate_spots_per_nucleus"] = len(spots) / n
    keep = spots["read"][pk >= threshold_peaks]
    reads = call(bases[bases["read"].isin(keep)], peaks, params)
    if reads.empty:
        out.update(
            reads_per_nucleus=0.0,
            frac_nuclei_with_read=0.0,
            frac_nuclei_2plus_reads=0.0,
            nucleus_kappa=float("nan"),
            spot_saturated=0.0,
            **{f"n_called_{b}": 0 for b in BASES},
        )
    else:
        per_cell = reads[reads["cell"] > 0].groupby("cell").size()
        conc = nucleus_concordance(reads)
        out.update(
            reads_per_nucleus=len(reads) / n,
            frac_nuclei_with_read=len(per_cell) / n,
            frac_nuclei_2plus_reads=float((per_cell >= 2).sum() / n),
            nucleus_kappa=float(conc.get("nucleus_kappa", np.nan)),
            spot_saturated=spot_saturation(data, reads),
            **{f"n_called_{b}": int((reads["barcode"] == b).sum()) for b in BASES},
        )
    out.update(channel_features(data, params, nuclei=nuclei))
    return out


def summarize_sbs(
    fields: list[dict],
    expected_mix: dict[str, float] | None = None,
    threshold_peaks: float = THRESHOLD_PEAKS,
) -> tuple[dict, list[str]]:
    """Pool SBS field rows using the locked `sbs_v1` objective and return (summary, issues)."""
    ev = evaluate_sbs_objective(fields, expected_mix=expected_mix)
    summary = dict(ev["summary"])
    summary["verdict"] = ev["verdict"]
    summary["feasible"] = ev["feasible"]
    summary["objective_version"] = ev["objective_version"]
    summary["threshold_peaks"] = float(threshold_peaks)
    summary["failures"] = list(ev["failures"])
    summary["warnings"] = list(ev["warnings"])
    summary["advice"] = list(ev["advice"])
    issues = [f"FAIL: {m}" for m in ev["failures"]] + [f"WARN: {m}" for m in ev["warnings"]]
    return summary, issues


def summarize_phenotype(fields: list[dict], channels: list[str]) -> tuple[dict, list[str]]:
    """Pool phenotype field rows using the locked `phenotype_v1` objective."""
    ev = evaluate_phenotype_objective(fields, channels)
    summary = dict(ev["summary"])
    summary["verdict"] = ev["verdict"]
    summary["feasible"] = ev["feasible"]
    summary["objective_version"] = ev["objective_version"]
    summary["failures"] = list(ev["failures"])
    summary["warnings"] = list(ev["warnings"])
    summary["advice"] = list(ev["advice"])
    issues = [f"FAIL: {m}" for m in ev["failures"]] + [f"WARN: {m}" for m in ev["warnings"]]
    return summary, issues


def format_report(
    acq: str, info: dict, summary: dict, warn: list[str], per_field: pd.DataFrame
) -> str:
    """Plain-text report with PASS / WARN / FAIL verdict and physics advice."""
    verdict = summary.get("verdict", "OK" if not warn else "WARN")
    lines = [f"{summary['kind'].upper()} report [{verdict}]: {acq}"]
    if info["objective"]:
        lines.append(f"objective {info['objective']}, {info['pixel_um']:.3f} um per pixel")
    lines.append(
        f"{summary['fields']} fields sampled, {summary['nuclei_per_field']:.0f} nuclei per field, "
        f"focus {summary.get('focus', float('nan')):.4f}"
    )
    if summary["kind"] == "sbs" and "reads_per_nucleus" in summary:
        thr = summary.get("threshold_peaks", THRESHOLD_PEAKS)
        lines += [
            "",
            f"nuclei with at least one read   {summary['frac_nuclei_with_read']:.1%}",
            f"nuclei with two or more reads   {summary['frac_nuclei_2plus_reads']:.1%}",
            f"reads per nucleus               {summary['reads_per_nucleus']:.2f}"
            f"   (threshold_peaks {thr:.0f})",
            f"candidate spots per nucleus     {summary['candidate_spots_per_nucleus']:.2f}",
            f"within-nucleus kappa            {summary.get('nucleus_kappa', float('nan')):.3f}",
            "called base mix G/T/A/C         "
            + " / ".join(f"{summary[f'mix_{b}']:.2f}" for b in BASES),
            "signal-to-noise G/T/A/C         "
            + " / ".join(f"{summary[f'snr_{b}']:.1f}" for b in BASES),
            "after unmixing  G/T/A/C         "
            + " / ".join(f"{summary[f'eff_snr_{b}']:.1f}" for b in BASES)
            + f"   (min {summary.get('min_eff_snr', float('nan')):.1f}, "
            f"weakest {summary['weakest_base']}, cond_W {summary.get('cond_W', float('nan')):.2f})",
        ]
    elif summary["kind"] == "phenotype":
        chans = [k[4:] for k in summary if k.startswith("snr_")]
        lines += ["", f"cells per field                 {summary['cells_per_field']:.0f}"]
        lines.append(f"median nucleus area (px)        {summary['nuclei_area_median']:.0f}")
        for c in chans:
            lines.append(
                f"{c:<18} contrast {summary[f'snr_{c}']:6.1f}, "
                f"{summary[f'range_used_{c}']:.1%} of camera range"
            )
    lines += ["", "per field:", per_field.round(3).to_string(index=False), ""]
    if warn:
        lines.extend(warn)
    else:
        lines.append("PASS: all QC gates satisfied")
    for tip in summary.get("advice", []):
        lines.append(f"ADVICE: {tip}")
    return "\n".join(lines)
