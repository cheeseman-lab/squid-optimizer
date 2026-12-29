"""Locked, versioned single-round QC and optimization objective contract.

Provides a single evaluator for `report`, `optimize`, `live`, and `hillclimb` so every tool uses
the exact same hard gates, tie-breaking rules, and PASS / WARN / FAIL thresholds.

SBS objective (`sbs_v1`):
  - Primary scalar: `min_eff_snr` (weakest base's post-unmixing effective SNR through brieflow's
    `transform_percentiles` matrix `W`, computed in float64).
  - Secondary tie-breaker: `harm_eff_snr - 0.15 * cond_W` (rewards balanced channels and lower
    crosstalk conditioning when `min_eff_snr` ties).
  - Hard gates (calibrated on paired single-cycle Nikon ground truth):
      * segmentation: median nuclei/field >= 100
      * focus: median normalized Laplacian variance >= 0.002 (when measured)
      * saturation: max base pixel saturation <= 1e-3 (0.1%)
      * unmixing: finite `min_eff_snr` and `cond_W <= 12.0`
      * base mix (when reads are called): no base < 0.05 or > 0.55 (unless custom expected mix)
      * read yield (when reads are called): `frac_nuclei_with_read >= 0.15`

Phenotype objective (`phenotype_v1`):
  - Primary scalar: `min_snr` (weakest channel's compartment foreground-over-background SNR).
  - Hard gates: no saturation (> 1e-3), no segmentation warnings, nuclei/field >= 100, finite SNR.
"""

from dataclasses import asdict, dataclass

import numpy as np

from squid_optimizer import BASES

SBS_OBJECTIVE_VERSION = "sbs_v1"
PHENOTYPE_OBJECTIVE_VERSION = "phenotype_v1"


@dataclass(frozen=True)
class SBSGates:
    """Calibrated PASS / WARN / FAIL thresholds for single-round SBS imaging."""

    min_nuclei_fail: int = 100
    min_nuclei_warn: int = 500
    min_focus_fail: float = 0.0002
    min_focus_warn: float = 0.0005
    sat_fail: float = 1e-3
    sat_warn: float = 2e-4
    spot_sat_fail: float = 0.02
    spot_sat_warn: float = 0.01
    eff_snr_fail: float = 6.0
    eff_snr_warn: float = 12.0
    cond_w_fail: float = 12.0
    cond_w_warn: float = 6.0
    frac_read_fail: float = 0.15
    frac_read_warn: float = 0.30
    min_base_mix_fail: float = 0.05
    max_base_mix_fail: float = 0.55
    min_base_mix_warn: float = 0.10
    max_base_mix_warn: float = 0.45
    mix_l1_warn: float = 0.35


@dataclass(frozen=True)
class PhenotypeGates:
    """Calibrated PASS / WARN / FAIL thresholds for single-round phenotype imaging."""

    min_nuclei_fail: int = 100
    min_nuclei_warn: int = 500
    min_focus_fail: float = 0.0002
    min_focus_warn: float = 0.0005
    sat_fail: float = 1e-3
    sat_warn: float = 2e-4
    snr_fail: float = 4.0
    snr_warn: float = 8.0
    dapi_snr_warn: float = 8.0


def evaluate_sbs_objective(
    field_dicts: list[dict],
    expected_mix: dict[str, float] | None = None,
    gates: SBSGates = SBSGates(),
) -> dict:
    """Evaluate pooled single-round SBS fields under the locked `sbs_v1` objective contract.

    Works both on `snr.channel_features` outputs (fast optimization loop) and on `report.sbs_field`
    outputs (which additionally include called-read yield, base mix, focus, and nucleus kappa).
    """
    from squid_optimizer.snr import advise, unmixed_metrics

    failures: list[str] = []
    warnings: list[str] = []

    if not field_dicts:
        return {
            "objective_version": SBS_OBJECTIVE_VERSION,
            "verdict": "FAIL",
            "feasible": False,
            "score": float("nan"),
            "secondary_score": float("nan"),
            "failures": ["no fields provided"],
            "warnings": [],
            "advice": [],
            "summary": {"kind": "sbs", "fields": 0},
            "gates": asdict(gates),
        }

    nuclei_med = float(np.median([f["n_nuclei"] for f in field_dicts]))
    focus_vals = [f["focus"] for f in field_dicts if np.isfinite(f.get("focus", np.nan))]
    focus_med = float(np.median(focus_vals)) if focus_vals else float("nan")

    if nuclei_med < gates.min_nuclei_fail:
        failures.append(f"only {nuclei_med:.0f} nuclei per field (below {gates.min_nuclei_fail})")
    elif nuclei_med < gates.min_nuclei_warn:
        warnings.append(f"only {nuclei_med:.0f} nuclei per field (below {gates.min_nuclei_warn})")

    if np.isfinite(focus_med):
        if focus_med < gates.min_focus_fail:
            failures.append(f"DAPI out of focus (focus {focus_med:.4f} < {gates.min_focus_fail})")
        elif focus_med < gates.min_focus_warn:
            warnings.append(f"soft DAPI focus (focus {focus_med:.4f} < {gates.min_focus_warn})")

    ok = [f for f in field_dicts if np.isfinite(f.get("snr_G", np.nan))]
    summary: dict = {
        "kind": "sbs",
        "fields": len(field_dicts),
        "valid_fields": len(ok),
        "nuclei_per_field": nuclei_med,
        "focus": focus_med,
    }
    if not ok:
        failures.append("no field had enough nuclei to extract spots")
        return {
            "objective_version": SBS_OBJECTIVE_VERSION,
            "verdict": "FAIL",
            "feasible": False,
            "score": float("nan"),
            "secondary_score": float("nan"),
            "failures": failures,
            "warnings": warnings,
            "advice": ["Check DAPI focus, exposure, and --nuclei-area limits."],
            "summary": summary,
            "gates": asdict(gates),
        }

    snr = {b: float(np.median([f[f"snr_{b}"] for f in ok])) for b in BASES}
    noise = {b: float(np.median([f[f"noise_{b}"] for f in ok])) for b in BASES}
    sat = {b: float(max(f[f"sat_{b}"] for f in ok)) for b in BASES}
    spot_sat = {b: float(max(f.get(f"spot_sat_{b}", 0.0) for f in ok)) for b in BASES}
    unmixed = unmixed_metrics([f.get("bright_spots") for f in ok], noise)

    min_eff = float(unmixed.get("min_eff_snr", np.nan))
    harm_eff = float(unmixed.get("harm_eff_snr", np.nan))
    cond_w = float(unmixed.get("cond_W", np.nan))
    max_sat = max(sat.values())
    max_spot_sat = max(spot_sat.values())
    is_sat = max_sat > gates.sat_fail or max_spot_sat > gates.spot_sat_fail

    summary.update({f"snr_{b}": snr[b] for b in BASES})
    summary.update({f"noise_{b}": noise[b] for b in BASES})
    summary.update({f"sat_{b}": sat[b] for b in BASES})
    summary.update({f"spot_sat_{b}": spot_sat[b] for b in BASES})
    summary.update({f"eff_snr_{b}": float(unmixed.get(f"eff_snr_{b}", np.nan)) for b in BASES})
    summary.update(
        {
            "min_eff_snr": min_eff,
            "harm_eff_snr": harm_eff,
            "cond_W": cond_w,
            "weakest_base": unmixed.get("bottleneck"),
            "max_sat": max_sat,
            "max_spot_sat": max_spot_sat,
            "saturated": is_sat,
            "spots_ge200_per_nucleus": float(
                np.median([f.get("spots_ge200_per_nucleus", np.nan) for f in ok])
            ),
        }
    )

    # Saturation gate (both whole-frame pixel saturation and bright-spot clipping)
    for b in BASES:
        if sat[b] > gates.sat_fail:
            failures.append(f"{b} saturated ({sat[b]:.2%} of pixels > {gates.sat_fail:.2%})")
        elif sat[b] > gates.sat_warn:
            warnings.append(f"{b} approaching pixel saturation ({sat[b]:.3%})")
        if spot_sat[b] > gates.spot_sat_fail:
            failures.append(
                f"{b} bright spots clipped ({spot_sat[b]:.1%} > {gates.spot_sat_fail:.1%})"
            )
        elif spot_sat[b] > gates.spot_sat_warn:
            warnings.append(f"{b} bright spots near clipping ({spot_sat[b]:.1%})")

    # Unmixing conditioning & effective SNR gate
    if not np.isfinite(min_eff):
        failures.append("unmixing failed (too few bright spots or singular crosstalk matrix)")
    else:
        if min_eff < gates.eff_snr_fail:
            failures.append(
                f"weakest base {summary['weakest_base']} eff_snr {min_eff:.1f} "
                f"(below fail floor {gates.eff_snr_fail:.1f})"
            )
        elif min_eff < gates.eff_snr_warn:
            warnings.append(
                f"weakest base {summary['weakest_base']} eff_snr {min_eff:.1f} "
                f"(below target {gates.eff_snr_warn:.1f})"
            )

    if np.isfinite(cond_w):
        if cond_w > gates.cond_w_fail:
            failures.append(f"crosstalk matrix ill-conditioned (cond(W)={cond_w:.1f})")
        elif cond_w > gates.cond_w_warn:
            warnings.append(f"elevated crosstalk conditioning (cond(W)={cond_w:.1f})")

    # Optional read-calling metrics (present in `report.sbs_field`)
    if all("frac_nuclei_with_read" in f for f in ok):
        total_n = max(sum(f["n_nuclei"] for f in ok), 1)
        for key in (
            "candidate_spots_per_nucleus",
            "reads_per_nucleus",
            "frac_nuclei_with_read",
            "frac_nuclei_2plus_reads",
        ):
            if all(key in f for f in ok):
                summary[key] = float(sum(f[key] * f["n_nuclei"] for f in ok) / total_n)

        called = {b: sum(int(f.get(f"n_called_{b}", 0)) for f in ok) for b in BASES}
        total_called = sum(called.values())
        if total_called > 0:
            mix = {b: called[b] / total_called for b in BASES}
            summary.update({f"mix_{b}": mix[b] for b in BASES})
            exp_mix = expected_mix or {b: 0.25 for b in BASES}
            mix_l1 = float(sum(abs(mix[b] - exp_mix[b]) for b in BASES))
            summary["mix_l1_vs_expected"] = mix_l1

            # Check base-mix starvation/collapse against expected mix
            lo_fail = min(gates.min_base_mix_fail, 0.5 * min(exp_mix.values()))
            hi_fail = max(gates.max_base_mix_fail, max(exp_mix.values()) + 0.25)
            lo_warn = min(gates.min_base_mix_warn, 0.7 * min(exp_mix.values()))
            hi_warn = max(gates.max_base_mix_warn, max(exp_mix.values()) + 0.15)
            for b in BASES:
                if mix[b] < lo_fail:
                    failures.append(f"base {b} starved ({mix[b]:.1%} of reads)")
                elif mix[b] > hi_fail:
                    failures.append(f"base {b} collapsed/dominant ({mix[b]:.1%} of reads)")
                elif mix[b] < lo_warn:
                    warnings.append(f"base {b} under-called ({mix[b]:.1%} of reads)")
                elif mix[b] > hi_warn:
                    warnings.append(f"base {b} over-called ({mix[b]:.1%} of reads)")
            if expected_mix is not None and mix_l1 > gates.mix_l1_warn:
                warnings.append(f"base mix L1 distance {mix_l1:.2f} vs expected mix")
        else:
            summary.update({f"mix_{b}": 0.0 for b in BASES})
            failures.append("zero reads called above threshold_peaks")

        frac_read = summary["frac_nuclei_with_read"]
        if frac_read < gates.frac_read_fail:
            failures.append(
                f"only {frac_read:.1%} of nuclei have a read (below {gates.frac_read_fail:.0%})"
            )
        elif frac_read < gates.frac_read_warn:
            warnings.append(
                f"{frac_read:.1%} of nuclei have a read (below {gates.frac_read_warn:.0%})"
            )

        kappas = [
            f["nucleus_kappa"] for f in ok if np.isfinite(f.get("nucleus_kappa", float("nan")))
        ]
        if kappas:
            summary["nucleus_kappa"] = float(np.median(kappas))
        spot_sats = [
            f["spot_saturated"] for f in ok if np.isfinite(f.get("spot_saturated", float("nan")))
        ]
        if spot_sats:
            summary["spot_saturated"] = float(max(spot_sats))

    feasible = len(failures) == 0
    verdict = "FAIL" if failures else ("WARN" if warnings else "PASS")
    secondary = (
        float(harm_eff - 0.15 * cond_w)
        if (np.isfinite(harm_eff) and np.isfinite(cond_w))
        else float("nan")
    )
    return {
        "objective_version": SBS_OBJECTIVE_VERSION,
        "verdict": verdict,
        "feasible": feasible,
        "score": min_eff,
        "secondary_score": secondary,
        "failures": failures,
        "warnings": warnings,
        "advice": advise(snr, sat, unmixed),
        "summary": summary,
        "unmixed": unmixed,
        "gates": asdict(gates),
    }


def evaluate_phenotype_objective(
    field_dicts: list[dict],
    channels: list[str],
    gates: PhenotypeGates = PhenotypeGates(),
) -> dict:
    """Evaluate pooled single-round phenotype fields under the locked `phenotype_v1` contract."""
    from squid_optimizer.phenotype import advise_phenotype

    failures: list[str] = []
    warnings: list[str] = []

    if not field_dicts:
        return {
            "objective_version": PHENOTYPE_OBJECTIVE_VERSION,
            "verdict": "FAIL",
            "feasible": False,
            "score": float("nan"),
            "failures": ["no fields provided"],
            "warnings": [],
            "advice": [],
            "summary": {"kind": "phenotype", "fields": 0},
            "gates": asdict(gates),
        }

    nuclei_med = float(np.median([f["n_nuclei"] for f in field_dicts]))
    cells_med = float(np.median([f["n_cells"] for f in field_dicts]))
    area_med = float(np.median([f["nuclei_area_median"] for f in field_dicts]))
    focus_med = float(np.median([f["focus"] for f in field_dicts]))

    snr = {c: float(np.nanmedian([f[f"snr_{c}"] for f in field_dicts])) for c in channels}
    dyn = {c: float(np.nanmedian([f[f"dyn_{c}"] for f in field_dicts])) for c in channels}
    sat = {c: float(max(f[f"sat_{c}"] for f in field_dicts)) for c in channels}
    shift = {
        c: (
            float(np.nanmedian([f[f"shift_{c}"] for f in field_dicts]))
            if any(np.isfinite(f.get(f"shift_{c}", np.nan)) for f in field_dicts)
            else float("nan")
        )
        for c in channels
    }
    seg_warn = sorted({w for f in field_dicts for w in f.get("warnings", [])})

    finite_snrs = [v for v in snr.values() if np.isfinite(v)]
    min_snr = float(min(finite_snrs)) if finite_snrs else float("nan")
    max_sat = max(sat.values()) if sat else 0.0
    is_sat = max_sat > gates.sat_fail

    if nuclei_med < gates.min_nuclei_fail:
        failures.append(f"only {nuclei_med:.0f} nuclei per field (below {gates.min_nuclei_fail})")
    elif nuclei_med < gates.min_nuclei_warn:
        warnings.append(f"only {nuclei_med:.0f} nuclei per field (below {gates.min_nuclei_warn})")

    if np.isfinite(focus_med):
        if focus_med < gates.min_focus_fail:
            failures.append(f"DAPI out of focus (focus {focus_med:.4f} < {gates.min_focus_fail})")
        elif focus_med < gates.min_focus_warn:
            warnings.append(f"soft DAPI focus (focus {focus_med:.4f} < {gates.min_focus_warn})")

    for c in channels:
        if sat[c] > gates.sat_fail:
            failures.append(f"{c} saturated ({sat[c]:.2%} > {gates.sat_fail:.2%})")
        elif sat[c] > gates.sat_warn:
            warnings.append(f"{c} approaching saturation ({sat[c]:.3%})")

    dapi_chans = [c for c in channels if c.upper().startswith("DAPI")]
    for c in dapi_chans:
        if np.isfinite(snr[c]) and snr[c] < gates.snr_fail:
            failures.append(f"{c} nuclei too faint (contrast {snr[c]:.1f} < {gates.snr_fail:.1f})")
        elif np.isfinite(snr[c]) and snr[c] < gates.dapi_snr_warn:
            warnings.append(f"{c} nuclei are faint (contrast {snr[c]:.1f})")

    if not np.isfinite(min_snr):
        failures.append("no channel produced finite compartment SNR")
    elif min_snr < gates.snr_fail:
        warnings.append(f"weakest channel contrast {min_snr:.1f} < {gates.snr_fail:.1f}")

    warnings.extend(seg_warn)

    summary = {
        "kind": "phenotype",
        "fields": len(field_dicts),
        "nuclei_per_field": nuclei_med,
        "cells_per_field": cells_med,
        "nuclei_area_median": area_med,
        "focus": focus_med,
        "min_snr": min_snr,
        "max_sat": max_sat,
        "saturated": is_sat,
        **{f"snr_{c}": snr[c] for c in channels},
        **{f"range_used_{c}": dyn[c] for c in channels},
        **{f"sat_{c}": sat[c] for c in channels},
    }
    advice = advise_phenotype(channels, snr, dyn, sat, shift, seg_warn)
    verdict = "FAIL" if failures else ("WARN" if warnings else "PASS")
    return {
        "objective_version": PHENOTYPE_OBJECTIVE_VERSION,
        "verdict": verdict,
        "feasible": len(failures) == 0,
        "score": min_snr,
        "failures": failures,
        "warnings": warnings,
        "advice": advice,
        "summary": summary,
        "gates": asdict(gates),
    }


def sbs_rank_key(ev: dict) -> tuple:
    """Sort key (higher is better) for comparing SBS `evaluate_sbs_objective` outputs."""
    score = ev.get("score", float("nan"))
    sec = ev.get("secondary_score", float("nan"))
    return (
        1 if ev.get("feasible") else 0,
        0 if ev.get("summary", {}).get("saturated") else 1,
        score if np.isfinite(score) else -1e9,
        sec if np.isfinite(sec) else -1e9,
    )
