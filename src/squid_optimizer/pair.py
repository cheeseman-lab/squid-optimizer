"""Before/after cycle QC: two consecutive cycles of the same fields, called with brieflow.

Checks both physical alignment (DAPI cross-correlation & shift, catching rotated/misaligned plates)
and chemistry cycling (same-base fraction vs chance, per-base carryover excess, transition entropy,
and read retention across the two cycles).
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

from squid_optimizer import BASES
from squid_optimizer.io import load_field


def dapi_alignment_qc(dapi_before: np.ndarray, dapi_after: np.ndarray, downsample: int = 4) -> dict:
    """Measure global DAPI shift (px) and post-shift Pearson correlation between two cycles."""
    a = dapi_before[::downsample, ::downsample].astype(np.float64)
    b = dapi_after[::downsample, ::downsample].astype(np.float64)
    a_sd, b_sd = float(np.std(a)), float(np.std(b))
    if a_sd < 1e-6 or b_sd < 1e-6:
        return {"shift_y_px": float("nan"), "shift_x_px": float("nan"), "dapi_corr": float("nan")}
    a_n = (a - float(np.mean(a))) / a_sd
    b_n = (b - float(np.mean(b))) / b_sd
    shift, _, _ = phase_cross_correlation(a_n, b_n, upsample_factor=4, normalization=None)
    aligned = ndi.shift(b_n, shift, order=1, mode="nearest")
    corr = float(np.mean(a_n * aligned))
    return {
        "shift_y_px": float(shift[0] * downsample),
        "shift_x_px": float(shift[1] * downsample),
        "shift_px": float(np.hypot(shift[0], shift[1]) * downsample),
        "dapi_corr": corr,
    }


def call_pair(
    acq_before,
    acq_after,
    well: str,
    fov: int,
    threshold_peaks: float,
    params,
    crop: int | None = None,
) -> pd.DataFrame:
    """Align two cycles on DAPI and run the brieflow two-cycle chain; returns the reads table."""
    from lib.sbs.align_cycles import align_cycles
    from lib.sbs.call_reads import call_reads
    from lib.sbs.compute_standard_deviation import compute_standard_deviation
    from lib.sbs.extract_bases import extract_bases
    from lib.sbs.find_peaks import find_peaks
    from lib.sbs.max_filter import max_filter
    from lib.shared.log_filter import log_filter

    from squid_optimizer.call import segment

    img_before = load_field(acq_before, well, fov, crop=crop)
    img_after = load_field(acq_after, well, fov, crop=crop)
    align_qc = dapi_alignment_qc(img_before[0], img_after[0])

    raw = np.array([img_before, img_after])
    aligned = np.asarray(
        align_cycles(
            raw, channel_order=["DAPI", *BASES], method="DAPI", upsample_factor=2, window=2
        )
    )
    nuclei = segment(aligned[0, 0], params)
    n_nuclei = int(nuclei.max())
    loged = log_filter(aligned, sigma=1, skip_index=0)
    peaks = find_peaks(compute_standard_deviation(loged, remove_index=0), width=params.peak_width)
    maxed = max_filter(loged, width=params.max_filter_width, remove_index=0)
    bases = extract_bases(
        peaks, maxed, nuclei, threshold_peaks, wildcards={"well": well, "tile": fov}, bases=BASES
    )
    reads = call_reads(
        bases,
        peaks_data=peaks,
        method=params.method,
        normalize_bases_first=getattr(params, "normalize_bases_first", True),
    )
    return reads.assign(
        n_nuclei=n_nuclei,
        dapi_corr=align_qc["dapi_corr"],
        shift_px=align_qc.get("shift_px", float("nan")),
    )


def summarize_pair(reads: pd.DataFrame, library_same: float | None = None) -> dict:
    """Summarize cycle-to-cycle transitions, carryover, alignment, and PASS / WARN / FAIL."""
    failures: list[str] = []
    warnings: list[str] = []

    if reads.empty or len(reads[reads["cell"] > 0]) == 0:
        return {
            "n_cells": 0,
            "verdict": "FAIL",
            "failures": ["no paired reads found inside nuclei"],
            "warnings": [],
        }

    # Alignment QC (if attached by call_pair)
    dapi_corr = (
        float(reads.groupby(["well", "tile"])["dapi_corr"].first().median())
        if "dapi_corr" in reads.columns
        else float("nan")
    )
    shift_px = (
        float(reads.groupby(["well", "tile"])["shift_px"].first().median())
        if "shift_px" in reads.columns
        else float("nan")
    )
    total_nuclei = (
        int(reads.groupby(["well", "tile"])["n_nuclei"].first().sum())
        if "n_nuclei" in reads.columns
        else 0
    )

    if np.isfinite(dapi_corr) and dapi_corr < 0.5:
        failures.append(
            f"DAPI correlation between cycles is {dapi_corr:.2f} (< 0.50): misaligned/rotated?"
        )
    elif np.isfinite(dapi_corr) and dapi_corr < 0.8:
        warnings.append(f"moderate DAPI correlation between cycles ({dapi_corr:.2f})")

    top = reads[reads["cell"] > 0].sort_values("peak", ascending=False)
    top = top.drop_duplicates(["well", "tile", "cell"])
    before, after = top["barcode"].str[0], top["barcode"].str[1]
    mix_b = before.value_counts(normalize=True).reindex(list(BASES), fill_value=0)
    mix_a = after.value_counts(normalize=True).reindex(list(BASES), fill_value=0)
    trans = pd.crosstab(before, after, normalize="index").reindex(
        index=list(BASES), columns=list(BASES), fill_value=0
    )

    same_base = float((before == after).mean())
    chance_same = float((mix_b * mix_a).sum())
    frac_cells = float(len(top) / total_nuclei) if total_nuclei > 0 else float("nan")

    # Normalized conditional transition entropy H(after | before) / log2(4) in [0, 1]
    cond_h = 0.0
    for b in BASES:
        p = trans.loc[b].to_numpy(dtype=float)
        nz = p[p > 0]
        h_b = float(-(nz * np.log2(nz)).sum()) if len(nz) else 0.0
        cond_h += float(mix_b[b]) * h_b
    norm_entropy = float(cond_h / 2.0)

    # Per-base carryover excess: P(after=b | before=b) - P(after=b)
    carryover_excess = {b: float(trans.loc[b, b] - mix_a[b]) for b in BASES}
    max_carryover_base = max(BASES, key=lambda b: carryover_excess[b])
    max_carryover = carryover_excess[max_carryover_base]

    if same_base >= chance_same:
        failures.append(
            f"same_base ({same_base:.3f}) >= chance ({chance_same:.3f}): "
            "carryover, no cycling, or uninformative calls"
        )
    elif max_carryover > 0.15:
        warnings.append(
            f"base {max_carryover_base} shows elevated self-transition excess "
            f"(+{max_carryover:.2f} over marginal)"
        )

    if norm_entropy < 0.75:
        warnings.append(f"low transition entropy ({norm_entropy:.2f}): calls skewed or stuck")
    if np.isfinite(frac_cells) and frac_cells < 0.15:
        warnings.append(f"only {frac_cells:.1%} of nuclei retained a paired read")

    verdict = "FAIL" if failures else ("WARN" if warnings else "PASS")
    detail = (
        "cycles cleanly, calls informative"
        if verdict == "PASS"
        else (
            "cycles with warnings"
            if verdict == "WARN"
            else "failed cycle QC: check alignment, cycling chemistry, or signal"
        )
    )
    return {
        "verdict": verdict,
        "detail": detail,
        "n_cells": int(len(top)),
        "n_nuclei": total_nuclei,
        "frac_nuclei_paired": frac_cells,
        "dapi_corr": dapi_corr,
        "shift_px": shift_px,
        "same_base": same_base,
        "chance_same_base": chance_same,
        "library_same_base": library_same,
        "transition_entropy_norm": norm_entropy,
        "carryover_excess": {b: round(v, 4) for b, v in carryover_excess.items()},
        "mix_before": mix_b.round(4).to_dict(),
        "mix_after": mix_a.round(4).to_dict(),
        "p_after_given_before": trans.round(4).to_dict(orient="index"),
        "failures": failures,
        "warnings": warnings,
    }
