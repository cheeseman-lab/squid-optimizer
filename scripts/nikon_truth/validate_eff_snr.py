"""Validate that 1-cycle post-unmixing effective SNR (`min_eff_snr`) tracks 12-cycle unmodified brieflow.

Builds realistic 12-cycle (4000 barcodes x 12 cycles x 4 channels) datasets for every optical
setting in Plate 4 by sampling real Squid spot intensity vectors conditioned on their Nikon ground-
truth base, runs unmodified multi-round brieflow (`transform_percentiles` + `call_barcodes`), and
compares the resulting exact 12-mer mapping rate against zero-parameter 1-cycle metrics.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR / "brieflow" / "workflow"))
from lib.sbs.call_reads import transform_percentiles  # noqa: E402

BASES_ALPHA = np.array(["A", "C", "G", "T"])


def simulate_12cycle_brieflow(sub: pd.DataFrame, barcodes: np.ndarray, rng: np.random.Generator):
    """Run unmodified 12-cycle brieflow unmixing on real Squid spots drawn per barcode base."""
    pools = {}
    for b in BASES_ALPHA:
        arr = sub.loc[sub.truth == b, ["A", "C", "G", "T"]].to_numpy(dtype=float)
        if len(arr) < 50:
            return None
        pools[b] = arr
    n_bc, n_cyc = barcodes.shape
    X12 = np.empty((n_bc, n_cyc, 4), dtype=float)
    for b in BASES_ALPHA:
        mask = barcodes == b
        X12[mask] = pools[b][rng.integers(0, len(pools[b]), size=int(mask.sum()))]
    peak_multi = np.std(X12, axis=1).mean(axis=1)

    flat = X12.reshape(-1, 4)
    _, W = transform_percentiles(flat[flat.sum(axis=1) > 0])
    Y = (W @ flat.T).T.reshape(n_bc, n_cyc, 4)
    called = BASES_ALPHA[Y.argmax(axis=2)]

    cut75 = np.percentile(peak_multi, 25)
    keep75 = peak_multi >= cut75
    flat75 = X12[keep75].reshape(-1, 4)
    _, W75 = transform_percentiles(flat75[flat75.sum(axis=1) > 0])
    Y75 = (W75 @ flat75.T).T.reshape(int(keep75.sum()), n_cyc, 4)
    c75 = BASES_ALPHA[Y75.argmax(axis=2)]

    return {
        "exact12_all": float((called == barcodes).all(axis=1).mean()),
        "exact12_top75": float((c75 == barcodes[keep75]).all(axis=1).mean()),
        "percyc_all": float((called == barcodes).mean()),
    }


def single_cycle_metrics(df: pd.DataFrame, ft: pd.DataFrame, model: dict, grp: str, setting: str):
    """Compute truth-free 1-cycle raw SNR, post-unmixing `min_eff_snr`, and legacy ridge score."""
    sel_ft = ft[(ft.run == "70_paired") if grp == "70_paired" else (ft.run != "70_paired")]
    sel_ft = sel_ft[sel_ft.setting == setting]
    sel_sp = df[(df.run == "70_paired") if grp == "70_paired" else (df.run != "70_paired")]
    sel_sp = sel_sp[
        (sel_sp.setting == setting) & (sel_sp["mode"] == "dens0.5") & (sel_sp.barcode.notna())
    ]
    if len(sel_ft) == 0 or len(sel_sp) < 200:
        return None
    snrs = {b: float(sel_ft[f"snr_{b}"].median()) for b in "GTAC"}
    noises = np.array([float(sel_ft[f"noise_{b}"].median()) for b in BASES_ALPHA], dtype=float)
    pk_cut = np.percentile(sel_sp.peak.to_numpy(), 70)
    bright = sel_sp[sel_sp.peak >= pk_cut][["A", "C", "G", "T"]].to_numpy(dtype=float)
    Y, W = transform_percentiles(bright)
    unmix_noise = np.sqrt((W**2) @ (noises**2))
    eff = np.array([np.percentile(Y[:, i], 90) for i in range(4)]) / np.maximum(unmix_noise, 1e-9)
    x = np.log([snrs[b] for b in "GTAC"])
    x = np.r_[x, x[1] - x[0], x[3] - x[2]]
    old = float(
        np.dot(model["targets"]["correct"]["coef"], x) + model["targets"]["correct"]["intercept"]
    )
    return {
        "min_snr": min(snrs.values()),
        "harm_snr": 4.0 / sum(1.0 / v for v in snrs.values()),
        "min_eff_snr": float(np.min(eff)),
        "harm_eff_snr": float(4.0 / np.sum(1.0 / np.maximum(eff, 0.1))),
        "cond_W": float(np.linalg.cond(W)),
        "old_snr_model": old,
    }


def main():
    df = pd.read_parquet(BASE_DIR / "out" / "truth_all.parquet")
    ft = pd.read_parquet(BASE_DIR / "out" / "features_vs_truth.parquet")
    lib_path = Path(os.environ.get("BARCODE_LIBRARY", BASE_DIR / "truth" / "barcode_library.tsv"))
    lib = pd.read_csv(lib_path, sep="\t")["prefix_map"].dropna().unique()
    model = json.loads(
        (BASE_DIR / "squid-optimizer" / "src" / "squid_optimizer" / "snr_model.json").read_text()
    )
    rng = np.random.default_rng(42)
    barcodes = np.array([list(b) for b in rng.choice(lib, size=4000, replace=False)])

    m100 = df[(df["mode"] == "thr100") & (df.truth.notna())].copy()
    for ch in BASES_ALPHA:
        m100[ch] = m100[ch].fillna(0.0).astype(float)

    for grp in ("70_paired", "unpaired"):
        sub_g = (
            m100[m100.run == "70_paired"] if grp == "70_paired" else m100[m100.run != "70_paired"]
        )
        rows = []
        for setting, g in sub_g.groupby("setting"):
            r12 = simulate_12cycle_brieflow(g, barcodes, rng)
            r1 = single_cycle_metrics(df, ft, model, grp, setting)
            if r12 and r1:
                rows.append({"setting": setting, **r12, **r1})
        R = pd.DataFrame(rows).sort_values("exact12_all", ascending=False)
        print(f"\n=== {grp} ({len(R)} settings): 1-cycle vs 12-cycle unmodified brieflow ===")
        cols = [
            "setting",
            "exact12_all",
            "exact12_top75",
            "min_eff_snr",
            "min_snr",
            "cond_W",
            "old_snr_model",
        ]
        print(R[cols].round(3).to_string(index=False))
        for feat in ("min_eff_snr", "harm_eff_snr", "min_snr", "harm_snr", "old_snr_model"):
            rho = spearmanr(R[feat], R["exact12_all"]).statistic
            r = pearsonr(R[feat], R["exact12_all"]).statistic
            rho75 = spearmanr(R[feat], R["exact12_top75"]).statistic
            print(
                f"  {feat:14s} | vs exact12_all: Spearman={rho:+.3f}, Pearson={r:+.3f} | vs top75: Spearman={rho75:+.3f}"
            )


if __name__ == "__main__":
    main()
