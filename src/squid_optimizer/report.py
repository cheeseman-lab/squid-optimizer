"""One-round report on an acquisition that already exists: are there enough spots, does it segment.

`report` looks at a few fields of one Squid acquisition folder and answers, without ground truth:

- SBS round (DAPI + MiSeq G/T/A/C): how many nuclei, how many spots and called reads per nucleus,
  what fraction of nuclei get a read, the base mix, per-base signal-to-noise and saturation.
- Phenotype round (any other channel set, z-stacks max-projected): how many nuclei (and cells, if a
  cell stain is named), focus, saturation and signal over background per channel.

It reads the objective from `acquisition parameters.json` when the folder has one, and scales the
nucleus area limits from their 4x values.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from squid_optimizer import BASES, CHANNELS

# nucleus area limits in pixels at 4x (0.94 um per pixel); scaled by (magnification / 4) ** 2
AREA_4X = (20, 700)
THRESHOLD_PEAKS = 200.0  # the fixed brieflow threshold_peaks of the Squid configs

# warning levels; loose on purpose, they flag broken rounds, not marginal ones
MIN_NUCLEI = 500
MIN_FRAC_NUCLEI_WITH_READ = 0.25
MIN_EFF_SNR = 10.0
SAT_LIMIT = 1e-3
MAX_MIX_FRACTION = 0.45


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
    """Spots, called reads and channel signal-to-noise for one (5, I, J) field."""
    from squid_optimizer.call import call, detect_spots, segment
    from squid_optimizer.check import focus_metric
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
        out.update(reads_per_nucleus=0.0, frac_nuclei_with_read=0.0, frac_nuclei_2plus_reads=0.0)
    else:
        per_cell = reads[reads["cell"] > 0].groupby("cell").size()
        out.update(
            reads_per_nucleus=len(reads) / n,
            frac_nuclei_with_read=len(per_cell) / n,
            frac_nuclei_2plus_reads=float((per_cell >= 2).sum() / n),
            **{f"n_called_{b}": int((reads["barcode"] == b).sum()) for b in BASES},
        )
    out.update(channel_features(data, params, nuclei=nuclei))
    return out


def summarize_sbs(fields: list[dict]) -> tuple[dict, list[str]]:
    """Pool SBS field rows into one summary and a list of warnings."""
    from squid_optimizer.snr import advise, unmixed_metrics

    ok = [f for f in fields if "snr_G" in f]
    warn = []
    summary = {
        "kind": "sbs",
        "fields": len(fields),
        "nuclei_per_field": float(np.median([f["n_nuclei"] for f in fields])),
        "focus": float(np.median([f["focus"] for f in fields])),
    }
    if summary["nuclei_per_field"] < MIN_NUCLEI:
        warn.append(f"only {summary['nuclei_per_field']:.0f} nuclei per field")
    if not ok:
        warn.append("no field had enough nuclei to look for spots")
        return summary, warn
    n = sum(f["n_nuclei"] for f in ok)
    for key in ("candidate_spots_per_nucleus", "reads_per_nucleus", "frac_nuclei_with_read"):
        summary[key] = float(sum(f[key] * f["n_nuclei"] for f in ok) / n)
    summary["frac_nuclei_2plus_reads"] = float(
        sum(f["frac_nuclei_2plus_reads"] * f["n_nuclei"] for f in ok) / n
    )
    called = {b: sum(f.get(f"n_called_{b}", 0) for f in ok) for b in BASES}
    total = max(sum(called.values()), 1)
    summary.update({f"mix_{b}": called[b] / total for b in BASES})
    snr = {b: float(np.median([f[f"snr_{b}"] for f in ok])) for b in BASES}
    noise = {b: float(np.median([f[f"noise_{b}"] for f in ok])) for b in BASES}
    sat = {b: float(max(f[f"sat_{b}"] for f in ok)) for b in BASES}
    unmixed = unmixed_metrics([f.get("bright_spots") for f in ok], noise)
    summary.update({f"snr_{b}": snr[b] for b in BASES})
    summary.update({f"eff_snr_{b}": unmixed.get(f"eff_snr_{b}", np.nan) for b in BASES})
    summary["min_eff_snr"] = unmixed.get("min_eff_snr", np.nan)
    summary["weakest_base"] = unmixed.get("bottleneck")
    summary["saturated"] = any(v > SAT_LIMIT for v in sat.values())

    if summary["frac_nuclei_with_read"] < MIN_FRAC_NUCLEI_WITH_READ:
        warn.append(
            f"{summary['frac_nuclei_with_read']:.0%} of nuclei have a read at threshold_peaks "
            f"{THRESHOLD_PEAKS:.0f} (below {MIN_FRAC_NUCLEI_WITH_READ:.0%})"
        )
    if np.isfinite(summary["min_eff_snr"]) and summary["min_eff_snr"] < MIN_EFF_SNR:
        warn.append(
            f"weakest base {summary['weakest_base']} has signal-to-noise "
            f"{summary['min_eff_snr']:.1f} after unmixing (below {MIN_EFF_SNR:.0f})"
        )
    top = max(BASES, key=lambda b: summary[f"mix_{b}"])
    if summary[f"mix_{top}"] > MAX_MIX_FRACTION:
        warn.append(f"{summary[f'mix_{top}']:.0%} of reads are called {top}")
    warn += [t for t in advise(snr, sat, unmixed) if "saturated" in t]
    return summary, warn


def summarize_phenotype(fields: list[dict], channels: list[str]) -> tuple[dict, list[str]]:
    """Pool phenotype field rows into one summary and a list of warnings."""
    from squid_optimizer.phenotype import advise_phenotype

    summary = {
        "kind": "phenotype",
        "fields": len(fields),
        "nuclei_per_field": float(np.median([f["n_nuclei"] for f in fields])),
        "cells_per_field": float(np.median([f["n_cells"] for f in fields])),
        "nuclei_area_median": float(np.median([f["nuclei_area_median"] for f in fields])),
        "focus": float(np.median([f["focus"] for f in fields])),
    }
    snr = {c: float(np.nanmedian([f[f"snr_{c}"] for f in fields])) for c in channels}
    dyn = {c: float(np.nanmedian([f[f"dyn_{c}"] for f in fields])) for c in channels}
    sat = {c: float(max(f[f"sat_{c}"] for f in fields)) for c in channels}
    shift = {
        c: float("nan") for c in channels
    }  # the stain-to-stain shift estimate is not used here
    summary.update({f"snr_{c}": snr[c] for c in channels})
    summary.update({f"range_used_{c}": dyn[c] for c in channels})
    summary["saturated"] = any(v > SAT_LIMIT for v in sat.values())
    seg_warn = [w for f in fields for w in f["warnings"]]
    # Keep segmentation and saturation warnings. The low-signal advice compares cells with the gaps
    # between them, which a confluent field does not have, so it is only kept for the nuclear stain.
    warn = [
        t
        for t in advise_phenotype(channels, snr, dyn, sat, shift, seg_warn)
        if t.startswith("Segmentation") or "saturated" in t
    ]
    dapi = [c for c in channels if c.upper().startswith("DAPI")]
    warn += [
        f"{c} nuclei are faint (signal over background {snr[c]:.1f})" for c in dapi if snr[c] < 8
    ]
    if summary["nuclei_per_field"] < MIN_NUCLEI:
        warn.append(f"only {summary['nuclei_per_field']:.0f} nuclei per field")
    return summary, warn


def format_report(
    acq: str, info: dict, summary: dict, warn: list[str], per_field: pd.DataFrame
) -> str:
    """Plain-text report."""
    lines = [f"{summary['kind'].upper()} report: {acq}"]
    if info["objective"]:
        lines.append(f"objective {info['objective']}, {info['pixel_um']:.3f} um per pixel")
    lines.append(
        f"{summary['fields']} fields sampled, {summary['nuclei_per_field']:.0f} nuclei per field"
    )
    if summary["kind"] == "sbs" and "reads_per_nucleus" in summary:
        lines += [
            "",
            f"nuclei with at least one read   {summary['frac_nuclei_with_read']:.1%}",
            f"nuclei with two or more reads   {summary['frac_nuclei_2plus_reads']:.1%}",
            f"reads per nucleus               {summary['reads_per_nucleus']:.2f}"
            f"   (threshold_peaks {THRESHOLD_PEAKS:.0f})",
            f"candidate spots per nucleus     {summary['candidate_spots_per_nucleus']:.2f}",
            "called base mix G/T/A/C         "
            + " / ".join(f"{summary[f'mix_{b}']:.2f}" for b in BASES),
            "signal-to-noise G/T/A/C         "
            + " / ".join(f"{summary[f'snr_{b}']:.1f}" for b in BASES),
            "after unmixing  G/T/A/C         "
            + " / ".join(f"{summary[f'eff_snr_{b}']:.1f}" for b in BASES)
            + f"   (weakest: {summary['weakest_base']})",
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
    lines.append("WARN: " + "\nWARN: ".join(warn) if warn else "OK: no warnings")
    return "\n".join(lines)
