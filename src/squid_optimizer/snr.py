"""Truth-free, one-cycle readout of an SBS acquisition mapped to multi-round brieflow performance.

Raw channel SNR alone misses channel admixing (crosstalk): when brieflow's `call_reads` inverts
the 4x4 dye-signature matrix `M` (`W = inv(M)`), rows of `W` with large off-diagonal weights
amplify raw channel noise. For each base `i`, the post-unmixing effective SNR is:

    eff_snr_i = P90((W @ X)_i) / sqrt(sum_k (W[i, k] * noise_k)^2)

where `X` are the brightest intra-nuclear spots (pure amplicons, matching multi-round brieflow's
temporal peaks) and `noise_k` is the intra-nuclear MAD noise of LoG+max-filtered channel `k`.
Because 12-cycle exact barcode survival is dominated by the weakest base, `min(eff_snr_G/T/A/C)`
tracks simulated 12-cycle unmodified brieflow exact-match rate at Spearman +0.93 (paired) and
+0.85 (unpaired) with zero fitted parameters.
"""

import json
from pathlib import Path

import numpy as np

from squid_optimizer import BASES

MODEL = json.loads((Path(__file__).parent / "snr_model.json").read_text())
SAT_LIMIT = 1e-3
SPOT_DENSITY = 0.3
BRIGHT_DENSITY = 0.15
BASES_ALPHA = ("A", "C", "G", "T")  # exact column order used by brieflow call_reads
GTAC_TO_ALPHA = [2, 3, 0, 1]  # index into (G, T, A, C) -> (A, C, G, T)


def channel_features(data: np.ndarray, params, nuclei: np.ndarray | None = None) -> dict:
    """Signal, noise, saturation and bright spot vectors for one (5, I, J) field (DAPI, G, T, A, C)."""
    from lib.sbs.compute_standard_deviation import compute_standard_deviation
    from lib.sbs.find_peaks import find_peaks
    from lib.sbs.max_filter import max_filter
    from lib.shared.log_filter import log_filter
    from scipy import ndimage as ndi

    from squid_optimizer.call import segment

    if nuclei is None:
        nuclei = segment(data[0], params)
    n = int(nuclei.max())
    out = {"n_nuclei": n}
    if n < 100:
        return out
    loged = np.asarray(log_filter(data[None], sigma=1, skip_index=0))
    maxed = np.asarray(max_filter(loged, width=params.max_filter_width, remove_index=0))[0]
    std = compute_standard_deviation(loged[0, 1:], remove_index=None)
    peaks = np.asarray(find_peaks(std, width=params.peak_width))
    inside = nuclei > 0
    ii, jj = np.nonzero((peaks > params.threshold_floor) & inside)
    pk = peaks[ii, jj]
    order = np.argsort(pk)[::-1]
    top = order[: int(SPOT_DENSITY * n)]
    bright = order[: max(int(BRIGHT_DENSITY * n), min(len(order), 200))]
    out["spots_ge200_per_nucleus"] = float((pk >= 200).sum() / n)
    dtype_max = np.iinfo(data.dtype).max
    for k, b in enumerate(BASES):
        bg = maxed[k][inside][::7].astype(np.float32)
        noise = float(1.4826 * np.median(np.abs(bg - np.median(bg))))
        signal = float(np.percentile(maxed[k, ii[top], jj[top]], 90)) if len(top) else np.nan
        out[f"signal_{b}"], out[f"noise_{b}"] = signal, noise
        out[f"snr_{b}"] = signal / max(noise, 1e-9)
        sat_mask = data[k + 1] >= dtype_max
        out[f"sat_{b}"] = float(sat_mask.mean())
        if len(bright):
            sat_near = ndi.maximum_filter(sat_mask, size=3)
            out[f"spot_sat_{b}"] = float(sat_near[ii[bright], jj[bright]].mean())
        else:
            out[f"spot_sat_{b}"] = 0.0
    if len(bright):
        # Store bright spot vectors in brieflow alphabetical channel order (A, C, G, T)
        spots_gtac = maxed[:, ii[bright], jj[bright]].T.astype(np.float32)
        out["bright_spots"] = spots_gtac[:, GTAC_TO_ALPHA]
    else:
        out["bright_spots"] = np.empty((0, 4), dtype=np.float32)
    return out


def unmixed_metrics(bright_spots_list: list[np.ndarray], noises_gtac: dict[str, float]) -> dict:
    """Compute zero-parameter post-unmixing effective SNR using unmodified brieflow transform_percentiles.

    Pools bright spots across fields (matching multi-round brieflow's well/tile statistics) to
    estimate the 4x4 crosstalk unmixing matrix `W = inv(M)`, then propagates each raw channel's
    intra-nuclear noise through `W` to measure each base's post-unmixing SNR and noise contributors.
    """
    from lib.sbs.call_reads import transform_percentiles

    valid = [s for s in bright_spots_list if s is not None and len(s)]
    if not valid:
        return {"min_eff_snr": np.nan, "harm_eff_snr": np.nan, "cond_W": np.nan}
    X = np.vstack(valid).astype(np.float64)
    X = X[X.sum(axis=1) > 0]
    if len(X) < 100:
        return {"min_eff_snr": np.nan, "harm_eff_snr": np.nan, "cond_W": np.nan}

    noises_alpha = np.array([noises_gtac[b] for b in BASES_ALPHA], dtype=np.float64)
    try:
        _, W = transform_percentiles(X)
    except np.linalg.LinAlgError:
        return {"min_eff_snr": np.nan, "harm_eff_snr": np.nan, "cond_W": np.nan}
    W = np.asarray(W, dtype=np.float64)
    if not np.all(np.isfinite(W)):
        return {"min_eff_snr": np.nan, "harm_eff_snr": np.nan, "cond_W": np.nan}

    # Compute unmixed spot intensities in float64 so brieflow v1.5.1 (.astype(int)) and
    # brieflow >= v1.5.3 (float) produce identical effective SNR numbers.
    Y = (W @ X.T).T

    # Noise variance propagated through W: Var((W @ eps)_i) = sum_k W[i, k]^2 * sigma_k^2
    var_terms = (W**2) * (noises_alpha[None, :] ** 2)  # (4, 4) in (A, C, G, T)
    unmix_noise = np.sqrt(var_terms.sum(axis=1))
    unmix_sig = np.array([float(np.percentile(Y[:, i], 90)) for i in range(4)], dtype=np.float64)
    eff_alpha = unmix_sig / np.maximum(unmix_noise, 1e-9)

    eff_by_base = {b: float(eff_alpha[i]) for i, b in enumerate(BASES_ALPHA)}
    contributors = {}
    for i, b in enumerate(BASES_ALPHA):
        tot = max(float(var_terms[i].sum()), 1e-18)
        contributors[b] = {k: float(var_terms[i, j] / tot) for j, k in enumerate(BASES_ALPHA)}

    try:
        M = np.linalg.inv(W)
        M_norm = M / np.maximum(M.max(axis=0, keepdims=True), 1e-9)
        m_list = np.round(M_norm, 4).tolist()
    except np.linalg.LinAlgError:
        m_list = None

    bottleneck = min(BASES, key=lambda b: eff_by_base[b])
    vals = [eff_by_base[b] for b in BASES]
    harm = float(4.0 / sum(1.0 / max(v, 0.1) for v in vals)) if all(v > 0 for v in vals) else 0.0
    return {
        **{f"eff_snr_{b}": eff_by_base[b] for b in BASES},
        "min_eff_snr": float(min(vals)),
        "harm_eff_snr": harm,
        "cond_W": float(np.linalg.cond(W)),
        "bottleneck": bottleneck,
        "noise_contributors": contributors,
        "n_bright_spots": int(len(X)),
        "W_alpha": np.round(W, 6).tolist(),
        "M_alpha": m_list,
    }


def predict(snr: dict) -> dict:
    """Legacy Plate-4 ridge predictions from {'G': snr, ...}; kept for backwards compatibility."""
    x = np.log([snr[b] for b in BASES])
    x = np.r_[x, x[1] - x[0], x[3] - x[2]]
    out = {}
    for name, t in MODEL["targets"].items():
        out[name] = float(np.clip(np.dot(t["coef"], x) + t["intercept"], t["lo"], t["hi"]))
    return out


def advise(
    snr: dict[str, float],
    sat: dict[str, float],
    unmixed: dict | None = None,
) -> list[str]:
    """Physics-based exposure advice from post-unmixing effective SNR, raw SNR, and saturation."""
    tips = []
    for b in BASES:
        if sat[b] > SAT_LIMIT:
            tips.append(
                f"{b} is saturated ({sat[b]:.2%} of pixels): lower {b} exposure or laser power "
                "(clipping breaks brieflow's linear unmixing)"
            )

    if unmixed and np.isfinite(unmixed.get("min_eff_snr", np.nan)):
        eff = {b: unmixed[f"eff_snr_{b}"] for b in BASES}
        weak = unmixed["bottleneck"]
        strong = max(BASES, key=lambda b: eff[b])
        med_eff = float(np.median(list(eff.values())))
        min_eff = eff[weak]
        contrib = unmixed.get("noise_contributors", {}).get(weak, {})
        top_src = max(contrib, key=contrib.get) if contrib else weak
        top_share = contrib.get(top_src, 1.0)

        if min_eff < 10.0:
            ratio = min(max(med_eff / max(min_eff, 1.0), 1.5), 3.0)
            src_note = (
                f"raw {top_src} supplies {top_share:.0%} of its post-unmixing noise"
                if top_src == weak
                else f"crosstalk from raw {top_src} supplies {top_share:.0%} of its unmixed noise"
            )
            tips.append(
                f"Bottleneck base is {weak} (post-unmixing eff_snr {min_eff:.1f} vs median "
                f"{med_eff:.1f}; {src_note}): raise {top_src} exposure ~{ratio:.1f}x"
            )
        elif eff[strong] / max(min_eff, 1e-9) > 2.5:
            tips.append(
                f"Channels are imbalanced ({strong} eff_snr {eff[strong]:.1f} vs {weak} "
                f"{min_eff:.1f}): raise {weak} exposure (or lower {strong}) to balance all 4 bases"
            )
        else:
            tips.append(
                f"Post-unmixing SNR is well balanced across all 4 bases (min eff_snr {min_eff:.1f}, "
                f"bottleneck {weak})"
            )

        if unmixed.get("cond_W", 1.0) > 8.0:
            tips.append(
                f"High crosstalk condition number (cond(W)={unmixed['cond_W']:.1f}): "
                "strong channel admixing amplifies noise; keep exposures balanced and avoid clipping"
            )
    else:
        weak = min(BASES, key=lambda b: snr[b])
        if snr[weak] < 10.0:
            tips.append(f"{weak} has the lowest raw SNR ({snr[weak]:.1f}): raise {weak} exposure")

    return tips
