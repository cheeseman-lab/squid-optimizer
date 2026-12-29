"""Fast PNG preview generators for DAPI/cell segmentation overlays and channel crops."""

import base64
import io

import matplotlib
import numpy as np
from skimage.segmentation import find_boundaries

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _stretch(img: np.ndarray, lo: float = 1.0, hi: float = 99.5) -> np.ndarray:
    arr = img.astype(np.float32)
    p_lo, p_hi = np.percentile(arr, [lo, hi])
    if p_hi <= p_lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - p_lo) / (p_hi - p_lo), 0.0, 1.0)


def _center_crop(arr: np.ndarray, size: int = 512) -> np.ndarray:
    h, w = arr.shape[:2]
    if h <= size and w <= size:
        return arr
    r0 = max((h - size) // 2, 0)
    c0 = max((w - size) // 2, 0)
    return arr[r0 : r0 + size, c0 : c0 + size]


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_sbs_preview(
    data: np.ndarray,
    nuclei: np.ndarray,
    title: str = "",
    crop_size: int = 440,
) -> str:
    """Render a 5-panel center-crop preview: DAPI+nuclei overlay and G/T/A/C with red saturation."""
    names = ["DAPI + Nuclei", "MiSeq G", "MiSeq T", "MiSeq A", "MiSeq C"]
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 2.9), facecolor="#0f172a")
    dtype_max = np.iinfo(data.dtype).max if np.issubdtype(data.dtype, np.integer) else 65535

    # Panel 0: DAPI with cyan nuclei boundary overlay
    dapi_c = _stretch(_center_crop(data[0], crop_size))
    nuc_c = _center_crop(nuclei, crop_size)
    bnd = find_boundaries(nuc_c, mode="inner")
    rgb = np.stack([dapi_c, dapi_c, dapi_c], axis=-1)
    rgb[bnd] = [0.15, 0.90, 0.95]
    axes[0].imshow(rgb)
    axes[0].set_title(names[0], color="#e2e8f0", fontsize=9, pad=4)
    axes[0].axis("off")

    for k in range(4):
        ch_raw = _center_crop(data[k + 1], crop_size)
        ch_s = _stretch(ch_raw, 5.0, 99.7)
        sat_mask = ch_raw >= dtype_max
        panel = np.stack([ch_s, ch_s, ch_s], axis=-1)
        panel[sat_mask] = [1.0, 0.15, 0.2]
        axes[k + 1].imshow(panel)
        sat_pct = 100.0 * float((data[k + 1] >= dtype_max).mean())
        lbl = f"{names[k + 1]}" + (f" (SAT {sat_pct:.2f}%)" if sat_pct > 0.05 else "")
        axes[k + 1].set_title(
            lbl, color="#fda4af" if sat_pct > 0.1 else "#e2e8f0", fontsize=9, pad=4
        )
        axes[k + 1].axis("off")

    if title:
        fig.suptitle(title, color="#94a3b8", fontsize=9, y=0.99)
    fig.tight_layout(pad=0.4)
    return _fig_to_b64(fig)


def render_phenotype_preview(
    imgs: dict[str, np.ndarray],
    nuclei: np.ndarray,
    cells: np.ndarray | None,
    dapi_channel: str,
    title: str = "",
    crop_size: int = 512,
) -> str:
    """Render segmentation overlay + each phenotype channel center crop with red saturation."""
    chans = list(imgs.keys())
    n_panels = 1 + len(chans)
    fig, axes = plt.subplots(1, n_panels, figsize=(2.7 * n_panels, 2.9), facecolor="#0f172a")
    if n_panels == 1:
        axes = [axes]

    # Panel 0: DAPI + nuclei (cyan) + cells (amber)
    dapi_c = _stretch(_center_crop(imgs[dapi_channel], crop_size))
    rgb = np.stack([dapi_c, dapi_c, dapi_c], axis=-1)
    if cells is not None:
        cbnd = find_boundaries(_center_crop(cells, crop_size), mode="inner")
        rgb[cbnd] = [0.98, 0.75, 0.15]
    nbnd = find_boundaries(_center_crop(nuclei, crop_size), mode="inner")
    rgb[nbnd] = [0.15, 0.90, 0.95]
    axes[0].imshow(rgb)
    axes[0].set_title("Segmentation", color="#e2e8f0", fontsize=9, pad=4)
    axes[0].axis("off")

    for idx, ch in enumerate(chans):
        raw_full = imgs[ch]
        dtype_max = (
            np.iinfo(raw_full.dtype).max
            if np.issubdtype(raw_full.dtype, np.integer)
            else float(raw_full.max())
        )
        ch_raw = _center_crop(raw_full, crop_size)
        ch_s = _stretch(ch_raw, 2.0, 99.6)
        panel = np.stack([ch_s, ch_s, ch_s], axis=-1)
        panel[ch_raw >= dtype_max] = [1.0, 0.15, 0.2]
        sat_pct = 100.0 * float((raw_full >= dtype_max).mean())
        lbl = ch + (f" (SAT {sat_pct:.2f}%)" if sat_pct > 0.05 else "")
        axes[idx + 1].imshow(panel)
        axes[idx + 1].set_title(
            lbl, color="#fda4af" if sat_pct > 0.1 else "#e2e8f0", fontsize=9, pad=4
        )
        axes[idx + 1].axis("off")

    if title:
        fig.suptitle(title, color="#94a3b8", fontsize=9, y=0.99)
    fig.tight_layout(pad=0.4)
    return _fig_to_b64(fig)
