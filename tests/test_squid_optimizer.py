"""Automated tests for squid-optimizer (unittest & pytest compatible).

Tests brieflow-backed spot detection/calling, post-unmixing effective SNR, locked `sbs_v1` gates,
Otto3 cycle-pair alignment/carryover QC, live Squid TCP auto-optimization (mocked hardware),
and the zero-dependency resumable hillclimber.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from squid_optimizer import BASES
from squid_optimizer.call import CallParams
from squid_optimizer.hillclimb import HillclimbConfig, run_hillclimb
from squid_optimizer.objective import SBSGates, evaluate_sbs_objective, sbs_rank_key
from squid_optimizer.pair import dapi_alignment_qc, summarize_pair
from squid_optimizer.report import sbs_field, summarize_sbs
from squid_optimizer.snr import channel_features, unmixed_metrics
from squid_optimizer.web.live_squid import (
    DEFAULT_4X_SBS_SPECS,
    EXPOSURE_FLOOR_MS,
    _adjust_exposure_or_power,
    propose_next_sbs_specs,
    run_live_optimization,
)


def make_synthetic_sbs_field(
    size: int = 384,
    n_grid: int = 12,
    gains: dict[str, float] | None = None,
    crosstalk_t_to_g: float = 0.6,
    noise_sd: float = 25.0,
    saturate_channel: str | None = None,
    blur_dapi: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Create a synthetic 16-bit (5, H, W) field with grid nuclei and 4-color nuclear spots."""
    rng = np.random.default_rng(seed)
    gains = gains or {"G": 1.0, "T": 1.0, "A": 1.0, "C": 1.0}
    data = rng.normal(500.0, noise_sd, size=(5, size, size))

    yy, xx = np.ogrid[:size, :size]
    step = size // (n_grid + 1)
    centers = []
    for r in range(1, n_grid + 1):
        for c in range(1, n_grid + 1):
            cy, cx = r * step, c * step
            centers.append((cy, cx))
            dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
            # Circular nucleus radius ~5 px (area ~78 px, well inside 4x 20-700 px limits)
            if not blur_dapi:
                data[0] += 8000.0 * np.exp(-dist2 / (2.0 * 3.5**2))

    if blur_dapi:
        data[0] = rng.normal(500.0, 2.0, size=(size, size))

    # Place 1 bright spot per nucleus with balanced G/T/A/C bases
    # Channel order: 1=G, 2=T, 3=A, 4=C
    spot_amp = 4000.0
    for idx, (cy, cx) in enumerate(centers):
        base = BASES[idx % 4]
        sy = cy + int(rng.integers(-2, 3))
        sx = cx + int(rng.integers(-2, 3))
        patch_y = slice(max(0, sy - 4), min(size, sy + 5))
        patch_x = slice(max(0, sx - 4), min(size, sx + 5))
        gy, gx = np.ogrid[patch_y, patch_x]
        psf = np.exp(-((gy - sy) ** 2 + (gx - sx) ** 2) / (2.0 * 1.1**2))
        if base == "G":
            data[1, patch_y, patch_x] += spot_amp * gains["G"] * psf
            data[2, patch_y, patch_x] += 0.08 * spot_amp * gains["T"] * psf
        elif base == "T":
            data[1, patch_y, patch_x] += crosstalk_t_to_g * spot_amp * gains["G"] * psf
            data[2, patch_y, patch_x] += spot_amp * gains["T"] * psf
        elif base == "A":
            data[3, patch_y, patch_x] += spot_amp * gains["A"] * psf
            data[4, patch_y, patch_x] += 0.15 * spot_amp * gains["C"] * psf
        elif base == "C":
            data[3, patch_y, patch_x] += 0.45 * spot_amp * gains["A"] * psf
            data[4, patch_y, patch_x] += spot_amp * gains["C"] * psf

    if saturate_channel is not None:
        ch_idx = 1 + BASES.index(saturate_channel)
        data[ch_idx, :30, :30] = 65535.0

    return np.clip(data, 0, 65535).astype(np.uint16)


class MockSquidClient:
    """Mock SquidClient writing synthetic TIFFs whose SNR scales with exposure above 150 ms."""

    def __init__(self, blur_after_iter: int | None = None):
        self.blur_after_iter = blur_after_iter
        self.moves: list[tuple[float, float]] = []
        self.snap_calls = 0

    def send(self, command: str, params: dict | None = None, timeout: float = 30.0) -> dict:
        if command == "move_to" and params:
            self.moves.append((float(params["x_mm"]), float(params["y_mm"])))
        return {"success": True}

    def get_full_status(self) -> dict:
        return {
            "connected": True,
            "python_exec_enabled": True,
            "error": None,
            "objective": "4x",
            "position": {"x_mm": 10.0, "y_mm": 20.0, "z_mm": 1.0},
            "channels": [],
        }

    def snap_fov_channels(
        self,
        save_dir: Path,
        well: str,
        fov_idx: int,
        x_mm: float,
        y_mm: float,
        channel_specs: list[dict],
    ) -> dict:
        self.snap_calls += 1
        img_dir = save_dir / "0"
        img_dir.mkdir(parents=True, exist_ok=True)
        # Map exposure/power -> effective gain (respecting 150 ms camera floor!)
        gains = {"G": 1.0, "T": 1.0, "A": 1.0, "C": 1.0}
        sat_ch = None
        tag_to_base = {"MiSeq_G": "G", "MiSeq_T": "T", "MiSeq_A": "A", "MiSeq_C": "C"}
        for sp in channel_specs:
            b = tag_to_base.get(sp["file_tag"])
            if b:
                eff_exp = max(float(sp["exposure_ms"]), EXPOSURE_FLOOR_MS)
                dose = (eff_exp / 300.0) * (float(sp["power_pct"]) / 100.0)
                # Make C intentionally dim until ~500 ms so optimizer must boost C
                base_scale = 0.22 if b == "C" else (0.65 if b == "T" else 1.0)
                gains[b] = dose * base_scale
                if dose > 2.8:
                    sat_ch = b

        blur = self.blur_after_iter is not None and f"iter_{self.blur_after_iter}" in str(save_dir)
        data = make_synthetic_sbs_field(
            gains=gains,
            saturate_channel=sat_ch,
            blur_dapi=blur,
            seed=fov_idx + 1,
        )
        tag_to_idx = {
            "DAPI": 0,
            "MiSeq_G": 1,
            "MiSeq_T": 2,
            "MiSeq_A": 3,
            "MiSeq_C": 4,
        }
        saved = []
        for sp in channel_specs:
            idx = tag_to_idx.get(sp["file_tag"], 0)
            out = img_dir / f"{well}_{fov_idx}_0_{sp['file_tag']}.tiff"
            tifffile.imwrite(out, data[idx])
            saved.append(str(out))
        return {"success": True, "result": {"saved": saved}}


class TestSBSObjectiveAndReport(unittest.TestCase):
    """Test brieflow spot calling, float64 unmixed_metrics, and locked `sbs_v1` gates."""

    def test_clean_sbs_field_passes_report_and_objective(self):
        params = CallParams(nuclei_area_min=20, nuclei_area_max=500)
        data = make_synthetic_sbs_field(gains={"G": 1.0, "T": 1.0, "A": 1.0, "C": 1.0}, seed=7)
        row = sbs_field(data, params, threshold_peaks=150.0)
        self.assertGreaterEqual(row["n_nuclei"], 120)
        self.assertGreater(row["frac_nuclei_with_read"], 0.7)

        gates = SBSGates(min_nuclei_warn=100, min_nuclei_fail=50)
        ev = evaluate_sbs_objective([row], gates=gates)
        self.assertEqual(
            ev["verdict"], "PASS", msg=f"unexpected issues: {ev['failures']} {ev['warnings']}"
        )
        self.assertTrue(ev["feasible"])
        self.assertGreater(ev["score"], 15.0)
        self.assertIsNotNone(ev["unmixed"]["M_alpha"])

        summary, issues = summarize_sbs([row], threshold_peaks=150.0)
        self.assertIn("min_eff_snr", summary)
        self.assertIn("cond_W", summary)
        self.assertGreater(summary["min_eff_snr"], 15.0)

    def test_dim_c_identified_as_bottleneck(self):
        params = CallParams(nuclei_area_min=20, nuclei_area_max=500)
        data = make_synthetic_sbs_field(gains={"G": 1.0, "T": 1.0, "A": 1.0, "C": 0.12}, seed=3)
        feat = channel_features(data, params)
        unm = unmixed_metrics([feat["bright_spots"]], {b: feat[f"noise_{b}"] for b in BASES})
        self.assertEqual(unm["bottleneck"], "C")
        self.assertLess(unm["eff_snr_C"], unm["eff_snr_A"])

    def test_bright_spot_clipping_fails_even_when_whole_frame_below_limit(self):
        params = CallParams(nuclei_area_min=20, nuclei_area_max=500)
        # Crank G high enough to clip bright G spots without exceeding 0.1% whole-frame pixels
        data = make_synthetic_sbs_field(gains={"G": 18.0, "T": 1.0, "A": 1.0, "C": 1.0}, seed=11)
        feat = channel_features(data, params)
        self.assertLess(feat["sat_G"], 1e-3)
        self.assertGreater(feat["spot_sat_G"], 0.02)
        ev = evaluate_sbs_objective([feat], gates=SBSGates(min_nuclei_warn=100))
        self.assertEqual(ev["verdict"], "FAIL")
        self.assertTrue(ev["summary"]["saturated"])
        self.assertTrue(any("bright spots clipped" in m for m in ev["failures"]))

    def test_saturation_and_blur_fail_hard_gates(self):
        params = CallParams(nuclei_area_min=20, nuclei_area_max=500)
        sat_data = make_synthetic_sbs_field(saturate_channel="G", seed=5)
        sat_row = sbs_field(sat_data, params, threshold_peaks=150.0)
        ev_sat = evaluate_sbs_objective([sat_row], gates=SBSGates(min_nuclei_warn=100))
        self.assertEqual(ev_sat["verdict"], "FAIL")
        self.assertFalse(ev_sat["feasible"])
        self.assertTrue(any("saturated" in m for m in ev_sat["failures"]))

        clean_data = make_synthetic_sbs_field(seed=5)
        clean_row = sbs_field(clean_data, params, threshold_peaks=150.0)
        ev_clean = evaluate_sbs_objective([clean_row], gates=SBSGates(min_nuclei_warn=100))
        self.assertGreater(sbs_rank_key(ev_clean), sbs_rank_key(ev_sat))

        blur_data = make_synthetic_sbs_field(blur_dapi=True, seed=5)
        blur_row = sbs_field(blur_data, params, threshold_peaks=150.0)
        ev_blur = evaluate_sbs_objective([blur_row])
        self.assertEqual(ev_blur["verdict"], "FAIL")
        self.assertFalse(ev_blur["feasible"])


class TestPairQC(unittest.TestCase):
    """Test DAPI alignment shift/correlation and cycle transition carryover diagnostics."""

    def test_dapi_alignment_qc_detects_shift_and_rotation(self):
        img = make_synthetic_sbs_field(size=256, n_grid=8, seed=1)[0]
        shifted = np.roll(np.roll(img, 8, axis=0), -12, axis=1)
        qc = dapi_alignment_qc(img, shifted, downsample=2)
        self.assertGreater(qc["dapi_corr"], 0.9)
        self.assertAlmostEqual(qc["shift_y_px"], -8.0, delta=3.0)
        self.assertAlmostEqual(qc["shift_x_px"], 12.0, delta=3.0)

        rng = np.random.default_rng(9)
        uncorrelated = rng.integers(0, 5000, size=img.shape, dtype=np.uint16)
        qc_bad = dapi_alignment_qc(img, uncorrelated, downsample=2)
        self.assertLess(qc_bad["dapi_corr"], 0.5)

    def test_summarize_pair_pass_and_carryover_fail(self):
        rng = np.random.default_rng(0)
        n = 400
        b1 = rng.choice(list(BASES), size=n)
        # Informative transitions: mostly change base (same_base ~ 0.15 < chance 0.25)
        b2 = np.array(
            [b if rng.random() < 0.15 else rng.choice([x for x in BASES if x != b]) for b in b1]
        )
        df_good = pd.DataFrame(
            {
                "well": "A1",
                "tile": 0,
                "cell": np.arange(1, n + 1),
                "peak": 500.0,
                "barcode": [a + b for a, b in zip(b1, b2)],
                "n_nuclei": n,
                "dapi_corr": 0.98,
                "shift_px": 2.1,
            }
        )
        res_good = summarize_pair(df_good, library_same=0.23)
        self.assertEqual(res_good["verdict"], "PASS")
        self.assertLess(res_good["same_base"], res_good["chance_same_base"])
        self.assertGreater(res_good["transition_entropy_norm"], 0.8)

        # Carryover / stuck chemistry: 90% identical base
        df_stuck = df_good.copy()
        df_stuck["barcode"] = [a + a for a in b1]
        res_stuck = summarize_pair(df_stuck)
        self.assertEqual(res_stuck["verdict"], "FAIL")
        self.assertTrue(any("same_base" in m for m in res_stuck["failures"]))


class TestLiveOptimizerAndHillclimb(unittest.TestCase):
    """Test 150 ms floor guardrails, live TCP loop, and zero-dependency hillclimber."""

    def test_exposure_floor_respects_150ms(self):
        # Dimming at 100 ms (below 150 ms floor) must reduce power, not exposure
        ne, npw, _ = _adjust_exposure_or_power(100.0, 90.0, 0.5)
        self.assertEqual(ne, 100.0)
        self.assertLess(npw, 90.0)

        # Brightening from 100 ms must scale from effective 150 ms floor
        ne2, npw2, _ = _adjust_exposure_or_power(100.0, 90.0, 2.0)
        self.assertGreaterEqual(ne2, 290.0)
        self.assertEqual(npw2, 90.0)

    def test_propose_never_raises_g_for_t_bottleneck(self):
        specs = [dict(s) for s in DEFAULT_4X_SBS_SPECS]
        fake_ev = {
            "score": 8.0,
            "summary": {
                "sat_G": 0.0,
                "sat_T": 0.0,
                "sat_A": 0.0,
                "sat_C": 0.0,
                "snr_G": 30.0,
                "snr_T": 10.0,
                "snr_A": 30.0,
                "snr_C": 25.0,
                "eff_snr_G": 20.0,
                "eff_snr_T": 8.0,
                "eff_snr_A": 25.0,
                "eff_snr_C": 20.0,
                "weakest_base": "T",
            },
            "unmixed": {
                "bottleneck": "T",
                "noise_contributors": {"T": {"G": 0.75, "T": 0.25, "A": 0.0, "C": 0.0}},
            },
        }
        next_specs, notes = propose_next_sbs_specs(specs, fake_ev, target_snr=14.0, iteration=2)
        g_before = next(s["exposure_ms"] for s in specs if s["file_tag"] == "MiSeq_G")
        g_after = next(s["exposure_ms"] for s in next_specs if s["file_tag"] == "MiSeq_G")
        t_before = next(s["exposure_ms"] for s in specs if s["file_tag"] == "MiSeq_T")
        t_after = next(s["exposure_ms"] for s in next_specs if s["file_tag"] == "MiSeq_T")
        self.assertEqual(g_after, g_before)
        self.assertGreater(t_after, t_before)
        self.assertTrue(notes)

    def test_live_optimization_with_mock_squid(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            out_root = Path(tmp) / "live_test"
            specs = [
                {
                    "name": "DAPI",
                    "file_tag": "DAPI",
                    "exposure_ms": 50.0,
                    "power_pct": 10.0,
                    "gain": 10.0,
                },
                {
                    "name": "MiSeq G",
                    "file_tag": "MiSeq_G",
                    "exposure_ms": 300.0,
                    "power_pct": 100.0,
                    "gain": 10.0,
                },
                {
                    "name": "MiSeq T",
                    "file_tag": "MiSeq_T",
                    "exposure_ms": 300.0,
                    "power_pct": 100.0,
                    "gain": 10.0,
                },
                {
                    "name": "MiSeq A",
                    "file_tag": "MiSeq_A",
                    "exposure_ms": 150.0,
                    "power_pct": 90.0,
                    "gain": 10.0,
                },
                {
                    "name": "MiSeq C",
                    "file_tag": "MiSeq_C",
                    "exposure_ms": 150.0,
                    "power_pct": 90.0,
                    "gain": 10.0,
                },
            ]
            mock = MockSquidClient()
            res = run_live_optimization(
                mode="sbs",
                out_root=out_root,
                channel_specs=specs,
                n_fovs=1,
                max_iters=3,
                target_snr=18.0,
                nuclei_area=(20, 500),
                client=mock,
            )
            self.assertGreaterEqual(len(res["iterations"]), 2)
            self.assertIsNotNone(res["best"])
            # C should have been boosted above starting 150 ms
            best_c = next(
                s["exposure_ms"] for s in res["best"]["specs"] if s["file_tag"] == "MiSeq_C"
            )
            self.assertGreater(best_c, 150.0)
            self.assertTrue((out_root / "live_summary.json").is_file())
            self.assertTrue((out_root / "recommended_settings.txt").is_file())
            # Returned stage to starting position
            self.assertEqual(mock.moves[-1], (10.0, 20.0))

    def test_hillclimb_improves_and_resumes(self):
        # Synthetic 4-base response surface peaking near G=350, T=650, A=200, C=550 ms
        optima = {"MiSeq_G": 350.0, "MiSeq_T": 650.0, "MiSeq_A": 200.0, "MiSeq_C": 550.0}

        def synth_eval(trial_idx: int, specs: list[dict]) -> dict:
            eff = {}
            sat = {}
            for b, tag in zip(BASES, ("MiSeq_G", "MiSeq_T", "MiSeq_A", "MiSeq_C")):
                sp = next(s for s in specs if s["file_tag"] == tag)
                exp = float(sp["exposure_ms"])
                # Smooth log-quadratic peak around optimum
                dist = abs(np.log(exp / optima[tag]))
                eff[b] = float(20.0 * np.exp(-1.8 * dist * dist))
                sat[b] = 0.005 if exp > 900.0 else 0.0
            weak = min(BASES, key=lambda b: eff[b])
            min_e = eff[weak]
            harm_e = float(4.0 / sum(1.0 / max(v, 0.1) for v in eff.values()))
            is_sat = any(v > 1e-3 for v in sat.values())
            return {
                "objective_version": "sbs_v1",
                "verdict": "FAIL" if is_sat else ("PASS" if min_e >= 12.0 else "WARN"),
                "feasible": not is_sat,
                "score": min_e,
                "secondary_score": harm_e - 0.3,
                "failures": ["saturated"] if is_sat else [],
                "warnings": [],
                "summary": {
                    "min_eff_snr": min_e,
                    "harm_eff_snr": harm_e,
                    "weakest_base": weak,
                    "cond_W": 2.0,
                    "saturated": is_sat,
                    **{f"eff_snr_{b}": eff[b] for b in BASES},
                    **{f"snr_{b}": eff[b] * 1.3 for b in BASES},
                    **{f"sat_{b}": sat[b] for b in BASES},
                },
                "unmixed": {
                    "bottleneck": weak,
                    "noise_contributors": {b: {b: 1.0} for b in BASES},
                },
            }

        start_specs = [
            {
                "name": "DAPI",
                "file_tag": "DAPI",
                "exposure_ms": 50.0,
                "power_pct": 10.0,
                "gain": 10.0,
            },
            {
                "name": "MiSeq G",
                "file_tag": "MiSeq_G",
                "exposure_ms": 300.0,
                "power_pct": 100.0,
                "gain": 10.0,
            },
            {
                "name": "MiSeq T",
                "file_tag": "MiSeq_T",
                "exposure_ms": 200.0,
                "power_pct": 100.0,
                "gain": 10.0,
            },
            {
                "name": "MiSeq A",
                "file_tag": "MiSeq_A",
                "exposure_ms": 200.0,
                "power_pct": 90.0,
                "gain": 10.0,
            },
            {
                "name": "MiSeq C",
                "file_tag": "MiSeq_C",
                "exposure_ms": 150.0,
                "power_pct": 90.0,
                "gain": 10.0,
            },
        ]
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            out_dir = Path(tmp) / "hc_run"
            # Run first 5 trials (high target_snr so it exercises full budget & resume)
            res1 = run_hillclimb(
                out_dir,
                start_specs,
                synth_eval,
                config=HillclimbConfig(max_trials=5, ref_interval=3, target_snr=19.95),
            )
            self.assertEqual(res1["n_trials"], 5)
            self.assertGreater(res1["best"]["score"], res1["ref_scores"][0])
            # Resume up to 9 trials (should append, never delete)
            res2 = run_hillclimb(
                out_dir,
                start_specs,
                synth_eval,
                config=HillclimbConfig(max_trials=9, ref_interval=3, target_snr=19.95),
            )
            self.assertGreaterEqual(res2["n_trials"], 6)
            self.assertGreaterEqual(res2["best"]["score"], res1["best"]["score"])
            self.assertGreaterEqual(len(res2["ref_scores"]), 2)
            self.assertTrue((out_dir / "trials.jsonl").is_file())
            self.assertTrue((out_dir / "best.json").is_file())
            self.assertTrue((out_dir / "summary.md").is_file())


if __name__ == "__main__":
    unittest.main()
