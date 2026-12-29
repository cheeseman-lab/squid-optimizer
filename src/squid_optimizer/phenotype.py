"""Single-round Phenotype optical QC and auto-optimization using brieflow segmentation.

Runs brieflow's watershed nuclei (`segment_nuclei`) and optional cell/cytoplasm (`segment_cells`)
segmentation on Squid phenotype fields, then measures compartment-specific foreground-to-background
SNR, dynamic range utilization, pixel saturation, focus, and inter-channel alignment shift.
"""

import re
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.registration import phase_cross_correlation

from squid_optimizer.call import CallParams, nuclei_threshold
from squid_optimizer.check import MAX_THRESHOLD_SHIFT, MIN_NUCLEI, focus_metric
from squid_optimizer.io import image_dir

TIFF_RE = re.compile(
    r"^([A-Z]\d+)_(\d+)_0_(.+)\.tiff$"
)  # z plane 0; other planes are found on load
SAT_LIMIT = 1e-3
MIN_COMPARTMENT_SNR = 8.0
MIN_DYNAMIC_RANGE = 0.05
MAX_DYNAMIC_RANGE = 0.85
MAX_SHIFT_PX = 2.0


def _names(acq: str | Path) -> list[str]:
    """One directory listing; a per-file `exists` is far too slow on a network mount."""
    import os

    return os.listdir(image_dir(acq))


def discover_channels(acq: str | Path) -> list[str]:
    """Return sorted list of channel names present in `<acq>/0/<well>_<fov>_0_<channel>.tiff`."""
    return sorted({m.group(3) for m in map(TIFF_RE.match, _names(acq)) if m})


def list_phenotype_fields(
    acq: str | Path,
    channels: list[str] | None = None,
    wells: list[str] | None = None,
) -> tuple[list[tuple[str, int]], list[str]]:
    """List (well, fov) pairs that contain all requested (or auto-discovered) channels."""
    found: dict[tuple[str, int], set[str]] = {}
    for m in map(TIFF_RE.match, _names(acq)):
        if m and not (wells and m.group(1) not in wells):
            found.setdefault((m.group(1), int(m.group(2))), set()).add(m.group(3))
    chans = channels or sorted(set().union(*found.values())) if found else (channels or [])
    return sorted(k for k, v in found.items() if set(chans) <= v), list(chans)


def load_phenotype_field(
    acq: str | Path,
    well: str,
    fov: int,
    channels: list[str],
    crop: int | None = None,
) -> dict[str, np.ndarray]:
    """Load one phenotype field as {channel_name: 2D array}, with optional centre crop.

    A z-stack (`<well>_<fov>_<z>_<channel>.tiff`) is max-projected, as brieflow does.
    """
    folder = image_dir(acq)
    imgs = {}
    for c in channels:
        arr = tifffile.imread(folder / f"{well}_{fov}_0_{c}.tiff")
        z = 1
        while (folder / f"{well}_{fov}_{z}_{c}.tiff").exists():
            arr = np.maximum(arr, tifffile.imread(folder / f"{well}_{fov}_{z}_{c}.tiff"))
            z += 1
        if crop and crop < min(arr.shape):
            i0, j0 = (arr.shape[0] - crop) // 2, (arr.shape[1] - crop) // 2
            arr = arr[i0 : i0 + crop, j0 : j0 + crop]
        imgs[c] = arr
    return imgs


def _clipped_otsu(img: np.ndarray, sigma: float = 2.0) -> float:
    smooth = ndi.gaussian_filter(img.astype(np.float32), sigma)
    return float(threshold_otsu(np.clip(smooth, None, np.percentile(smooth, 99.9))))


def _channel_shift(ref: np.ndarray, img: np.ndarray, downsample: int = 4) -> float:
    """Subpixel shift (full-res px) between `img` and `ref` when structures correlate (r >= 0.3)."""
    r = ref[::downsample, ::downsample].astype(np.float64)
    t = img[::downsample, ::downsample].astype(np.float64)
    r_sd, t_sd = float(np.std(r)), float(np.std(t))
    if r_sd < 1e-6 or t_sd < 1e-6:
        return float("nan")
    r = (r - float(np.mean(r))) / r_sd
    t = (t - float(np.mean(t))) / t_sd
    shift, _, _ = phase_cross_correlation(r, t, upsample_factor=4, normalization=None)
    # Only trust shift if aligned images share correlated structure (different stains often do not)
    aligned = ndi.shift(t, shift, order=1, mode="nearest")
    corr = float(np.mean(r * aligned))
    if not np.isfinite(corr) or corr < 0.3:
        return float("nan")
    return float(np.hypot(shift[0], shift[1]) * downsample)


def evaluate_phenotype_field(
    imgs: dict[str, np.ndarray],
    dapi_channel: str,
    cyto_channel: str | None,
    params: CallParams,
) -> dict:
    """Run brieflow watershed segmentation + per-channel compartment QC on one phenotype field."""
    import lib.shared.segment_watershed as _sw

    if not hasattr(_sw, "regionprops"):
        _sw.regionprops = regionprops

    if dapi_channel not in imgs:
        raise ValueError(f"DAPI channel {dapi_channel!r} not in field channels {list(imgs)}")
    dapi = imgs[dapi_channel]

    thr_nuc = nuclei_threshold(dapi)
    raw_thr_nuc = float(threshold_otsu(ndi.gaussian_filter(dapi, 2)))
    nuclei = _sw.segment_nuclei(
        dapi,
        threshold=thr_nuc,
        area_min=params.nuclei_area_min,
        area_max=params.nuclei_area_max,
    )
    n_nuclei = int(nuclei.max())
    nuc_areas = np.bincount(nuclei.ravel())[1:] if n_nuclei else np.array([0])
    nuc_mask = nuclei > 0

    cells = None
    n_cells = 0
    cell_area_med = np.nan
    cyto_area_med = np.nan
    cell_thr = np.nan
    if n_nuclei >= 50 and cyto_channel and cyto_channel in imgs:
        cyto_img = imgs[cyto_channel]
        cell_thr = _clipped_otsu(cyto_img, sigma=2.0)
        cells = _sw.segment_cells(cyto_img, nuclei, threshold=cell_thr, add_nuclei=True)
        cell_ids = np.unique(cells)
        n_cells = int(len(cell_ids) - (1 if 0 in cell_ids else 0))
        if n_cells:
            c_areas = np.bincount(cells.ravel())[1:]
            c_areas = c_areas[c_areas > 0]
            cell_area_med = float(np.median(c_areas))
            cyto_only = (cells > 0) & (~nuc_mask)
            cyto_area_med = float(cyto_only.sum() / max(n_cells, 1))

    if cells is not None and n_cells >= 50:
        fg_cell = cells > 0
    elif n_nuclei:
        # no cell stain: take everything within one nucleus radius of a nucleus as "cell"
        radius = float(np.sqrt(np.median(nuc_areas) / np.pi))
        fg_cell = ndi.distance_transform_edt(~nuc_mask) <= radius
    else:
        fg_cell = nuc_mask
    bg_mask = ~fg_cell

    warnings = []
    if n_nuclei < MIN_NUCLEI:
        warnings.append(f"only {n_nuclei} nuclei segmented")
    if raw_thr_nuc > MAX_THRESHOLD_SHIFT * thr_nuc:
        warnings.append(
            f"debris pulls unclipped DAPI Otsu to {raw_thr_nuc:.0f} (clipped {thr_nuc:.0f})"
        )
    frac_max = float((nuc_areas >= 0.9 * params.nuclei_area_max).mean()) if n_nuclei else 0.0
    if frac_max > 0.2:
        warnings.append("many nuclei near area_max: check --nuclei-area for this objective")
    if cyto_channel and n_nuclei >= 50 and n_cells < 0.5 * n_nuclei:
        warnings.append(f"only {n_cells}/{n_nuclei} cells segmented on {cyto_channel}")

    out = {
        "n_nuclei": n_nuclei,
        "n_cells": n_cells,
        "nuclei_threshold": thr_nuc,
        "otsu_unclipped": raw_thr_nuc,
        "nuclei_area_median": float(np.median(nuc_areas)) if n_nuclei else 0.0,
        "cell_area_median": cell_area_med,
        "cyto_area_median": cyto_area_med,
        "cell_threshold": cell_thr,
        "frac_nuclei_at_area_max": frac_max,
        "focus": focus_metric(dapi),
        "warnings": warnings,
    }

    for ch, arr in imgs.items():
        dtype_max = (
            float(np.iinfo(arr.dtype).max)
            if np.issubdtype(arr.dtype, np.integer)
            else float(arr.max())
        )
        sat = float((arr >= dtype_max).mean())
        out[f"sat_{ch}"] = sat
        # Background outside cells; foreground inside nuclei for DAPI, inside cells for other stains
        fg_use = nuc_mask if ch == dapi_channel else fg_cell
        if fg_use.sum() >= 100 and bg_mask.sum() >= 100:
            bg_vals = arr[bg_mask][::11].astype(np.float32)
            fg_vals = arr[fg_use][::7].astype(np.float32)
            bg_med = float(np.median(bg_vals))
            bg_mad = float(1.4826 * np.median(np.abs(bg_vals - bg_med)))
            fg_p90 = float(np.percentile(fg_vals, 90))
            fg_p99 = float(np.percentile(fg_vals, 99))
            snr = (fg_p90 - bg_med) / max(bg_mad, 1.0)
            dyn = (fg_p99 - bg_med) / max(dtype_max - bg_med, 1.0)
        else:
            bg_med = bg_mad = fg_p90 = fg_p99 = snr = dyn = float("nan")
        out[f"bg_{ch}"] = bg_med
        out[f"noise_{ch}"] = bg_mad
        out[f"fg90_{ch}"] = fg_p90
        out[f"snr_{ch}"] = float(snr)
        out[f"dyn_{ch}"] = float(dyn)
        out[f"shift_{ch}"] = 0.0 if ch == dapi_channel else _channel_shift(dapi, arr)

    snrs = [out[f"snr_{ch}"] for ch in imgs if np.isfinite(out[f"snr_{ch}"])]
    out["min_snr"] = float(min(snrs)) if snrs else float("nan")
    out["saturated"] = any(out[f"sat_{ch}"] > SAT_LIMIT for ch in imgs)
    return out


def advise_phenotype(
    channels: list[str],
    snr: dict[str, float],
    dyn: dict[str, float],
    sat: dict[str, float],
    shift: dict[str, float],
    seg_warnings: list[str],
) -> list[str]:
    """Plain-language optimization advice for phenotype channels and segmentation."""
    tips = []
    for w in sorted(set(seg_warnings)):
        tips.append(f"Segmentation: {w}")
    for ch in channels:
        if sat[ch] > SAT_LIMIT:
            tips.append(f"{ch} is saturated ({sat[ch]:.2%} of pixels): cut exposure or power")
        elif np.isfinite(snr[ch]) and snr[ch] < MIN_COMPARTMENT_SNR:
            boost = min(max(MIN_COMPARTMENT_SNR / max(snr[ch], 0.5), 1.5), 4.0)
            tips.append(
                f"{ch} has low compartment SNR ({snr[ch]:.1f}, dynamic range {dyn[ch]:.1%}): "
                f"raise exposure ~{boost:.1f}x"
            )
        elif np.isfinite(dyn[ch]) and dyn[ch] < MIN_DYNAMIC_RANGE:
            tips.append(
                f"{ch} uses only {dyn[ch]:.1%} of sensor dynamic range (SNR {snr[ch]:.1f}): "
                "consider raising exposure ~2x for better bit depth"
            )
        elif np.isfinite(dyn[ch]) and dyn[ch] > MAX_DYNAMIC_RANGE:
            tips.append(
                f"{ch} is near ceiling ({dyn[ch]:.1%} of dynamic range): lower exposure slightly "
                "to leave headroom for brighter cells"
            )
        if np.isfinite(shift[ch]) and shift[ch] > MAX_SHIFT_PX:
            tips.append(
                f"{ch} is shifted {shift[ch]:.1f} px relative to DAPI: "
                "check filter wheel or alignment"
            )
    if not tips:
        weak = min(channels, key=lambda c: snr[c])
        tips.append(
            f"All channels pass QC (min compartment SNR {snr[weak]:.1f} on {weak}, no saturation)"
        )
    return tips
