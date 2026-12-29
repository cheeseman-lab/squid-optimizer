"""Command line: score one acquisition, or tabulate several scored acquisitions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from squid_optimizer import BASES, PAIRS
from squid_optimizer.io import list_fields, load_field, pick_central_fields, pick_fields

SAT_LIMIT = 0.001
MIX_L1_LIMIT = 0.30


def run_field(job: tuple) -> dict:
    """Detect spots on one field and return its bases table, peak scores and nuclei count."""
    from squid_optimizer.call import detect_spots, saturation, segment

    acq, well, fov, crop, params = job
    data = load_field(acq, well, fov, crop)
    nuclei = segment(data[0], params)
    bases, peaks = detect_spots(data, nuclei, well, fov, params)
    spots = bases.drop_duplicates("read")[["read", "i", "j"]].copy()
    spots["peak"] = peaks[spots["i"].to_numpy(), spots["j"].to_numpy()]
    return {
        "well": well,
        "fov": fov,
        "n_nuclei": int(nuclei.max()),
        "bases": bases,
        "peaks_at_spots": spots,
        "peaks": peaks,
        "data_sat": saturation(data),
        "data": data,
    }


def score_field(res: dict, params, reads_per_nucleus: float | None, threshold: float | None, mix):
    """Call reads on one field at a matched read density or a fixed threshold, then summarize."""
    from squid_optimizer.call import call, spot_saturation
    from squid_optimizer.score import select_reads, summarize

    bases = res["bases"]
    if threshold is not None:
        keep = res["peaks_at_spots"].query("peak >= @threshold")["read"]
        bases, used = bases[bases["read"].isin(keep)], threshold
    else:
        bases, used = select_reads(bases, res["peaks"], res["n_nuclei"], reads_per_nucleus)
    reads = call(bases, res["peaks"], params)
    row = {"well": res["well"], "fov": res["fov"], "threshold_peaks": used}
    row.update(summarize(reads, res["n_nuclei"], mix))
    row["spot_saturated"] = spot_saturation(res["data"], reads)
    row.update({f"sat_{c}": float(v) for c, v in zip(["DAPI", *BASES], res["data_sat"])})
    if not reads.empty:
        reads = reads.assign(fov=res["fov"])
    return row, reads


def plot_ratios(reads: pd.DataFrame, path: Path, title: str) -> None:
    """Histograms of log2(G/T) and log2(A/C) for reads called as either base of the pair."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, (pair, (a, b)) in zip(axes, PAIRS.items()):
        sub = reads[reads["barcode"].isin([a, b])]
        x = np.log2(sub[a].clip(lower=1) / sub[b].clip(lower=1))
        for base in (a, b):
            ax.hist(
                x[sub["barcode"] == base],
                bins=120,
                range=(-8, 8),
                alpha=0.6,
                label=f"called {base}",
            )
        ax.set_xlabel(f"log2({a}/{b}) at spot")
        ax.set_ylabel("reads")
        ax.legend(frameon=False)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cmd_score(args: argparse.Namespace) -> None:
    """Score one acquisition and write score.json, fields.tsv, reads.parquet and ratios.png."""
    from squid_optimizer.call import CallParams
    from squid_optimizer.score import summarize

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = CallParams(
        peak_width=args.peak_width,
        method=args.method,
        nuclei_area_min=args.nuclei_area[0],
        nuclei_area_max=args.nuclei_area[1],
        position_correct=args.position_correct,
    )
    mix = dict(zip(BASES, args.expected_mix)) if args.expected_mix else None
    fields = pick_fields(list_fields(args.acq, args.wells), args.fields)
    if not fields:
        raise SystemExit(f"no complete fields found under {args.acq}")
    jobs = [(args.acq, w, f, args.crop, params) for w, f in fields]
    results = _map_jobs(run_field, jobs, args.jobs)

    skipped = [(r["well"], r["fov"]) for r in results if r["n_nuclei"] < args.min_nuclei]
    results = [r for r in results if r["n_nuclei"] >= args.min_nuclei]
    if not results:
        raise SystemExit(f"every field has fewer than {args.min_nuclei} nuclei")
    rows, all_reads = [], []
    for res in results:
        row, reads = score_field(res, params, args.reads_per_nucleus, args.threshold_peaks, mix)
        rows.append(row)
        all_reads.append(reads)
    per_field = pd.DataFrame(rows)
    reads = pd.concat([r for r in all_reads if len(r)], ignore_index=True)
    n_nuclei = int(per_field["n_nuclei"].sum())

    pooled = summarize(reads, n_nuclei, mix)
    pooled["frac_nuclei_with_read"] = float(
        reads.groupby("fov")["cell"].nunique().sum() / max(n_nuclei, 1)
    )
    sweep = []
    for t in args.sweep:
        t_rows = [score_field(res, params, None, t, mix)[0] for res in results]
        t_df = pd.DataFrame(t_rows)
        sweep.append(
            {
                "threshold_peaks": t,
                "reads_per_nucleus": float(t_df["n_reads"].sum() / max(n_nuclei, 1)),
                "frac_nuclei_with_read": float(
                    (t_df["frac_nuclei_with_read"] * t_df["n_nuclei"]).sum() / max(n_nuclei, 1)
                ),
                "GT_ashman_d": float(t_df["GT_ashman_d"].median()),
                "AC_ashman_d": float(t_df["AC_ashman_d"].median()),
                "q_median": float(t_df["q_median"].median()),
            }
        )

    density = []
    for d in args.density_sweep:
        d_rows, d_reads = zip(*[score_field(res, params, d, None, mix) for res in results])
        d_reads = pd.concat([r for r in d_reads if len(r)], ignore_index=True)
        d_pooled = summarize(d_reads, n_nuclei, mix) if len(d_reads) else {}
        density.append(
            {
                "reads_per_nucleus": d,
                "threshold_peaks_median": float(pd.DataFrame(d_rows)["threshold_peaks"].median()),
                **{
                    k: d_pooled.get(k, np.nan)
                    for k in ("score", "GT_ashman_d", "AC_ashman_d", "GT_n", "AC_n", "q_median")
                },
                **{f"mix_{b}": d_pooled.get(f"mix_{b}", np.nan) for b in BASES},
            }
        )

    sat = {c: float(per_field[f"sat_{c}"].max()) for c in ["DAPI", *BASES]}
    flags = []
    if max(sat[b] for b in BASES) > SAT_LIMIT or per_field["spot_saturated"].max() > 0.01:
        flags.append("saturated")
    if pooled["mix_l1_vs_expected"] > MIX_L1_LIMIT:
        flags.append("base_mix_skewed")
    if args.threshold_peaks is None and pooled["reads_per_nucleus"] < 0.9 * args.reads_per_nucleus:
        flags.append("too_few_spots_for_target_density")
    result = {
        "acq": str(args.acq),
        "n_fields": len(results),
        "skipped_fields_few_nuclei": skipped,
        "mode": "fixed_threshold" if args.threshold_peaks is not None else "matched_density",
        "reads_per_nucleus_target": args.reads_per_nucleus,
        "threshold_peaks_median": float(per_field["threshold_peaks"].median()),
        "score": pooled["score"],
        "score_field_median": float(per_field["score"].median()),
        "score_field_min": float(per_field["score"].min()),
        "flags": flags,
        "pooled": pooled,
        "max_saturated_pixel_fraction": sat,
        "max_spot_saturated": float(per_field["spot_saturated"].max()),
        "threshold_sweep": sweep,
        "density_sweep": density,
        "params": vars(params),
    }
    (out / "score.json").write_text(json.dumps(result, indent=2))
    per_field.to_csv(out / "fields.tsv", sep="\t", index=False)
    reads.to_parquet(out / "reads.parquet")
    plot_ratios(reads, out / "ratios.png", f"{Path(args.acq).name}  score {pooled['score']:.2f}")
    print(json.dumps({k: result[k] for k in ("score", "score_field_median", "flags")}))
    print(
        per_field[
            [
                "well",
                "fov",
                "n_nuclei",
                "threshold_peaks",
                "frac_nuclei_with_read",
                "GT_ashman_d",
                "AC_ashman_d",
                "q_median",
                "mix_G",
                "mix_T",
                "mix_A",
                "mix_C",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


def cmd_compare(args: argparse.Namespace) -> None:
    """Print one row per scored acquisition, best score first."""
    rows = []
    for d in args.dirs:
        r = json.loads((Path(d) / "score.json").read_text())
        p = r["pooled"]
        rows.append(
            {
                "run": Path(d).name,
                "score": r["score"],
                "GT_d": p["GT_ashman_d"],
                "AC_d": p["AC_ashman_d"],
                "GT_overlap": p["GT_overlap"],
                "AC_overlap": p["AC_overlap"],
                "q_median": p["q_median"],
                "nuclei_with_read": p["frac_nuclei_with_read"],
                "kappa": p.get("nucleus_kappa", np.nan),
                "thr": r["threshold_peaks_median"],
                **{
                    f"{pair}_d@{d['reads_per_nucleus']:g}": d[f"{pair}_ashman_d"]
                    for d in r.get("density_sweep", [])
                    if d["reads_per_nucleus"] == args.bright_density
                    for pair in ("GT", "AC")
                },
                **{b: p[f"mix_{b}"] for b in BASES},
                "flags": ",".join(r["flags"]),
            }
        )
    print(pd.DataFrame(rows).sort_values("score", ascending=False).round(3).to_string(index=False))


def _check_field(job: tuple) -> dict:
    from squid_optimizer.check import check_field

    acq, well, fov, crop, params, target = job
    return {
        "well": well,
        "fov": fov,
        **check_field(load_field(acq, well, fov, crop), params, target),
    }


def cmd_check(args: argparse.Namespace) -> None:
    """Preflight: segmentation, saturation, focus and spot density on a few fields."""
    from squid_optimizer.call import CallParams

    params = CallParams(nuclei_area_min=args.nuclei_area[0], nuclei_area_max=args.nuclei_area[1])
    fields = pick_fields(list_fields(args.acq, args.wells), args.fields)
    if not fields:
        raise SystemExit(f"no complete fields found under {args.acq}")
    jobs = [(args.acq, w, f, args.crop, params, args.reads_per_nucleus) for w, f in fields]
    rows = _map_jobs(_check_field, jobs, args.jobs)
    df = pd.DataFrame(rows)
    cols = ["well", "fov", "n_nuclei", "nuclei_threshold", "otsu_unclipped", "nuclei_area_median"]
    cols += ["focus", "spots_per_nucleus", *[f"sat_{b}" for b in BASES]]
    print(df[cols].round(4).to_string(index=False))
    bad = df[df["warnings"].str.len() > 0]
    for _, r in bad.iterrows():
        print(f"WARN {r['well']}_{r['fov']}: " + "; ".join(r["warnings"]))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        df.to_json(Path(args.out) / "check.json", orient="records", indent=2)
    print(f"{len(df) - len(bad)}/{len(df)} fields pass")


def _snr_field(job: tuple) -> dict:
    from squid_optimizer.check import focus_metric
    from squid_optimizer.snr import channel_features

    acq, well, fov, crop, params = job
    data = load_field(acq, well, fov, crop)
    feat = channel_features(data, params)
    feat["focus"] = focus_metric(data[0])
    return {"well": well, "fov": fov, **feat}


def _map_jobs(fn, jobs: list, n_jobs: int) -> list:
    """Run jobs in a process pool when n_jobs > 1, falling back to serial if SemLock is blocked."""
    if n_jobs > 1:
        try:
            with ProcessPoolExecutor(n_jobs) as pool:
                return list(pool.map(fn, jobs))
        except PermissionError:
            pass
    return [fn(j) for j in jobs]


def cmd_optimize(args: argparse.Namespace) -> None:
    """Rank one or more SBS acquisitions of one cycle using the locked `sbs_v1` objective."""
    from squid_optimizer.call import CallParams
    from squid_optimizer.objective import evaluate_sbs_objective, sbs_rank_key

    params = CallParams(nuclei_area_min=args.nuclei_area[0], nuclei_area_max=args.nuclei_area[1])
    rows, tips, details, rank_keys = [], {}, {}, {}
    for acq in args.acq:
        fields = pick_fields(list_fields(acq, args.wells), args.fields)
        if not fields:
            raise SystemExit(f"no complete fields found under {acq}")
        jobs = [(acq, w, f, args.crop, params) for w, f in fields]
        field_dicts = _map_jobs(_snr_field, jobs, args.jobs)
        valid_fields = [d for d in field_dicts if np.isfinite(d.get("snr_G", np.nan))]
        if not valid_fields:
            raise SystemExit(f"no field under {acq} had enough nuclei")

        ev = evaluate_sbs_objective(field_dicts)
        summary = ev["summary"]
        unmixed = ev.get("unmixed") or {}
        name = Path(acq).name if Path(acq).name != "0" else Path(acq).parent.name
        rows.append(
            {
                "acquisition": name,
                "verdict": ev["verdict"],
                "fields": len(valid_fields),
                "min_eff_snr": summary.get("min_eff_snr", np.nan),
                "harm_eff_snr": summary.get("harm_eff_snr", np.nan),
                **{f"eff_{b}": summary.get(f"eff_snr_{b}", np.nan) for b in BASES},
                "bottleneck": summary.get("weakest_base", "?"),
                "cond_W": summary.get("cond_W", np.nan),
                **{f"snr_{b}": summary.get(f"snr_{b}", np.nan) for b in BASES},
                "saturated": summary.get("saturated", False),
            }
        )
        tips[name] = ev["advice"]
        rank_keys[name] = sbs_rank_key(ev)
        details[name] = {
            "verdict": ev["verdict"],
            "feasible": ev["feasible"],
            "failures": ev["failures"],
            "warnings": ev["warnings"],
            "summary": summary,
            "unmixed": {k: v for k, v in unmixed.items() if k != "W_alpha"},
        }
    rows.sort(key=lambda r: rank_keys[r["acquisition"]], reverse=True)
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    for name in table["acquisition"]:
        print(f"\n{name} [{details[name]['verdict']}]:")
        for fmsg in details[name]["failures"]:
            print(f"  FAIL: {fmsg}")
        for tip in tips[name]:
            print(f"  - {tip}")
    best = table.iloc[0]
    print(f"\nBest: {best['acquisition']}" + (" (but saturated)" if best["saturated"] else ""))
    print(
        "Ranked by locked sbs_v1 objective (feasible -> min_eff_snr -> harm_eff_snr - 0.15*cond_W)."
    )
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "optimize.json").write_text(
            json.dumps(
                {"table": table.to_dict("records"), "advice": tips, "details": details},
                indent=2,
                default=float,
            )
        )


def _phenotype_field(job: tuple) -> dict:
    from squid_optimizer.phenotype import evaluate_phenotype_field, load_phenotype_field

    acq, well, fov, channels, dapi_ch, cyto_ch, crop, params = job
    imgs = load_phenotype_field(acq, well, fov, channels, crop)
    return {"well": well, "fov": fov, **evaluate_phenotype_field(imgs, dapi_ch, cyto_ch, params)}


def cmd_optimize_phenotype(args: argparse.Namespace) -> None:
    """Segment nuclei/cells with brieflow and rank phenotype acquisitions by compartment SNR."""
    from squid_optimizer.call import CallParams
    from squid_optimizer.phenotype import (
        SAT_LIMIT,
        advise_phenotype,
        list_phenotype_fields,
    )

    params = CallParams(nuclei_area_min=args.nuclei_area[0], nuclei_area_max=args.nuclei_area[1])
    rows, tips, per_acq_fields = [], {}, {}
    for acq in args.acq:
        all_fields, channels = list_phenotype_fields(acq, args.channels, args.wells)
        if not all_fields:
            raise SystemExit(f"no complete phenotype fields found under {acq}")
        fields = pick_fields(all_fields, args.fields)
        dapi_ch = args.dapi_channel
        if dapi_ch not in channels:
            raise SystemExit(f"DAPI channel {dapi_ch!r} not found in {channels}")
        cyto_ch = args.cyto_channel
        if cyto_ch is None:
            others = [c for c in channels if c != dapi_ch]
            cyto_ch = others[0] if others else None
        jobs = [(acq, w, f, channels, dapi_ch, cyto_ch, args.crop, params) for w, f in fields]
        f_rows = _map_jobs(_phenotype_field, jobs, args.jobs)
        df = pd.DataFrame(f_rows)
        snr = {c: float(df[f"snr_{c}"].median()) for c in channels}
        dyn = {c: float(df[f"dyn_{c}"].median()) for c in channels}
        sat = {c: float(df[f"sat_{c}"].max()) for c in channels}
        shift = {c: float(df[f"shift_{c}"].median()) for c in channels}
        seg_warns = [w for wl in df["warnings"] for w in wl]
        name = Path(acq).name if Path(acq).name != "0" else Path(acq).parent.name
        min_snr = float(np.nanmin(list(snr.values())))
        rows.append(
            {
                "acquisition": name,
                "fields": len(df),
                "nuclei_med": int(round(df["n_nuclei"].median())),
                "cells_med": int(round(df["n_cells"].median())),
                "focus": float(df["focus"].median()),
                "min_snr": min_snr,
                **{f"snr_{c}": snr[c] for c in channels},
                **{f"dyn_{c}": dyn[c] for c in channels},
                "saturated": any(v > SAT_LIMIT for v in sat.values()),
                "seg_warnings": len(seg_warns),
            }
        )
        tips[name] = advise_phenotype(channels, snr, dyn, sat, shift, seg_warns)
        per_acq_fields[name] = f_rows

    table = pd.DataFrame(rows).sort_values(
        ["saturated", "seg_warnings", "min_snr"], ascending=[True, True, False]
    )
    print(table.round(3).to_string(index=False))
    for name in table["acquisition"]:
        print(f"\n{name}:")
        for tip in tips[name]:
            print(f"  - {tip}")
    best = table.iloc[0]
    print(f"\nBest: {best['acquisition']}" + (" (but saturated)" if best["saturated"] else ""))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "optimize_phenotype.json").write_text(
            json.dumps(
                {"table": table.to_dict("records"), "advice": tips, "fields": per_acq_fields},
                indent=2,
            )
        )


def _pair_field(job: tuple):
    from squid_optimizer.pair import call_pair

    return call_pair(*job)


def cmd_pair(args: argparse.Namespace) -> None:
    """Before/after same-base test on two acquisitions of the same fields."""
    from squid_optimizer.call import CallParams
    from squid_optimizer.pair import summarize_pair

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = CallParams(
        peak_width=args.peak_width,
        method=args.method,
        nuclei_area_min=args.nuclei_area[0],
        nuclei_area_max=args.nuclei_area[1],
    )
    both = sorted(
        set(list_fields(args.before, args.wells)) & set(list_fields(args.after, args.wells))
    )
    fields = pick_fields(both, args.fields)
    jobs = [
        (args.before, args.after, w, f, args.threshold_peaks, params, args.crop) for w, f in fields
    ]
    reads = _map_jobs(_pair_field, jobs, args.jobs)
    reads = pd.concat(reads, ignore_index=True)
    result = summarize_pair(reads, args.library_same)
    result.update(
        before=str(args.before),
        after=str(args.after),
        n_fields=len(fields),
        threshold_peaks=args.threshold_peaks,
    )
    (out / "pair.json").write_text(json.dumps(result, indent=2))
    reads.to_parquet(out / "pair_reads.parquet")
    print(json.dumps(result, indent=2))


def _report_sbs_field(job: tuple) -> dict:
    from squid_optimizer.report import sbs_field

    acq, well, fov, crop, params, threshold_peaks = job
    return {
        "well": well,
        "fov": fov,
        **sbs_field(load_field(acq, well, fov, crop), params, threshold_peaks=threshold_peaks),
    }


def cmd_report(args: argparse.Namespace) -> None:
    """Report on an existing acquisition: spots and reads per nucleus (SBS) or segmentation."""
    from squid_optimizer import report as rp
    from squid_optimizer.call import CallParams
    from squid_optimizer.phenotype import list_phenotype_fields

    info = rp.acquisition_info(args.acq)
    area = args.nuclei_area or rp.nuclei_area_limits(info["magnification"])
    params = CallParams(
        method=args.method,
        nuclei_area_min=area[0],
        nuclei_area_max=area[1],
    )
    kind = args.kind if args.kind != "auto" else rp.detect_kind(args.acq)
    if kind == "sbs":
        fields = pick_central_fields(list_fields(args.acq, args.wells), args.fields)
        if not fields:
            raise SystemExit(f"no complete SBS fields found under {args.acq}")
        jobs = [(args.acq, w, f, args.crop, params, args.threshold_peaks) for w, f in fields]
        rows = _map_jobs(_report_sbs_field, jobs, args.jobs)
        mix = dict(zip(BASES, args.expected_mix)) if args.expected_mix else None
        summary, warn = rp.summarize_sbs(
            rows, expected_mix=mix, threshold_peaks=args.threshold_peaks
        )
        cols = ["well", "fov", "n_nuclei", "frac_nuclei_with_read", "reads_per_nucleus"]
        cols += ["candidate_spots_per_nucleus", "nucleus_kappa", "focus"] + [
            f"snr_{b}" for b in BASES
        ]
    else:
        all_fields, channels = list_phenotype_fields(args.acq, args.channels, args.wells)
        fields = pick_central_fields(all_fields, args.fields)
        if not fields:
            raise SystemExit(f"no complete fields found under {args.acq}")
        if args.dapi_channel not in channels:
            raise SystemExit(f"DAPI channel {args.dapi_channel!r} not found in {channels}")
        jobs = [
            (args.acq, w, f, channels, args.dapi_channel, args.cyto_channel, args.crop, params)
            for w, f in fields
        ]
        rows = _map_jobs(_phenotype_field, jobs, args.jobs)
        summary, warn = rp.summarize_phenotype(rows, channels)
        cols = ["well", "fov", "n_nuclei", "n_cells", "nuclei_area_median", "focus"]
        cols += [f"snr_{c}" for c in channels]
    per_field = pd.DataFrame(rows)
    per_field = per_field[[c for c in cols if c in per_field]]
    print(rp.format_report(str(args.acq), info, summary, warn, per_field))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        keep = [{k: v for k, v in r.items() if k != "bright_spots"} for r in rows]
        (Path(args.out) / "report.json").write_text(
            json.dumps(
                {
                    "acquisition": str(args.acq),
                    "info": info,
                    "summary": summary,
                    "warnings": warn,
                    "fields": keep,
                },
                indent=2,
                default=float,
            )
        )


def _load_specs_arg(specs_path: str | None) -> list[dict]:
    from squid_optimizer.web.live_squid import DEFAULT_4X_SBS_SPECS

    if not specs_path:
        return [dict(s) for s in DEFAULT_4X_SBS_SPECS]
    return json.loads(Path(specs_path).read_text())


def _load_positions_arg(pos_path: str | None) -> list[tuple[float, float]] | None:
    if not pos_path:
        return None
    raw = json.loads(Path(pos_path).read_text())
    return [
        (float(p["x"]), float(p["y"])) if isinstance(p, dict) else (float(p[0]), float(p[1]))
        for p in raw
    ]


def cmd_live(args: argparse.Namespace) -> None:
    """Run headless live Squid auto-optimization over TCP (never modifies saved profiles)."""
    from squid_optimizer.web.live_squid import (
        SquidClient,
        format_recommended_settings,
        run_live_optimization,
    )

    specs = _load_specs_arg(args.specs)
    positions = _load_positions_arg(args.positions)
    client = SquidClient(host=args.host, port=args.port)
    res = run_live_optimization(
        mode=args.mode,
        out_root=Path(args.out),
        channel_specs=specs,
        n_fovs=args.fields,
        step_mm=args.step_mm,
        positions=positions,
        max_iters=args.max_iters,
        target_snr=args.target_snr,
        max_exposure_ms=args.max_exposure_ms,
        nuclei_area=tuple(args.nuclei_area),
        dapi_channel=args.dapi_channel,
        cyto_channel=args.cyto_channel,
        run_preflight=not args.no_preflight,
        on_update=lambda u: print(u["logs"][-1], flush=True) if u.get("logs") else None,
        client=client,
    )
    print("\n" + format_recommended_settings(res.get("best")))


def cmd_hillclimb(args: argparse.Namespace) -> None:
    """Run (or resume) a zero-dependency hillclimb on Squid settings."""
    from squid_optimizer.hillclimb import HillclimbConfig, SquidLiveEvaluator, run_hillclimb
    from squid_optimizer.web.live_squid import SquidClient, format_recommended_settings

    specs = _load_specs_arg(args.specs)
    positions = _load_positions_arg(args.positions)
    cfg = HillclimbConfig(
        mode=args.mode,
        max_trials=args.max_trials,
        ref_interval=args.ref_interval,
        target_snr=args.target_snr,
        min_exposure_ms=args.min_exposure_ms,
        max_exposure_ms=args.max_exposure_ms,
    )
    ev = SquidLiveEvaluator(
        out_dir=Path(args.out),
        mode=args.mode,
        n_fovs=args.fields,
        step_mm=args.step_mm,
        positions=positions,
        nuclei_area=tuple(args.nuclei_area),
        dapi_channel=args.dapi_channel,
        cyto_channel=args.cyto_channel,
        client=SquidClient(host=args.host, port=args.port),
    )
    ev.prepare(specs)
    try:
        res = run_hillclimb(
            out_dir=Path(args.out),
            initial_specs=specs,
            evaluator=ev,
            config=cfg,
            on_trial=lambda t: print(
                f"Trial {t['trial']:02d} [{t['kind']} | {t['verdict']}]: "
                f"score={t['score']:.2f} ({t['reason']})",
                flush=True,
            ),
        )
    finally:
        ev.cleanup()
    print("\n" + format_recommended_settings(res.get("best")))


def cmd_ui(args: argparse.Namespace) -> None:
    """Launch the local Squid Optical Optimizer web UI."""
    from squid_optimizer.web.server import serve

    serve(host=args.host, port=args.port, open_browser=not args.no_browser)


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    s = sub.add_parser("score", help="score one Squid acquisition")
    s.add_argument("--acq", required=True, help="acquisition folder (the one holding `0/`)")
    s.add_argument("--out", required=True)
    s.add_argument("--wells", nargs="+")
    s.add_argument("--fields", type=int, help="number of fields to sample (default: all)")
    s.add_argument(
        "--crop", type=int, help="centre crop in px, to skip dim field edges and save time"
    )
    s.add_argument(
        "--reads-per-nucleus",
        type=float,
        default=0.5,
        help="matched read density used for the headline score",
    )
    s.add_argument("--threshold-peaks", type=float, help="use a fixed threshold instead")
    s.add_argument("--sweep", type=float, nargs="*", default=[100, 200, 400, 800])
    s.add_argument(
        "--density-sweep",
        type=float,
        nargs="*",
        default=[0.05, 0.1, 0.25, 0.5],
        help="also score at these read densities; the low ones show bright-spot separation",
    )
    s.add_argument("--peak-width", type=int, default=10)
    s.add_argument("--method", default="percentile", choices=["percentile", "median"])
    s.add_argument(
        "--expected-mix",
        type=float,
        nargs=4,
        metavar=("G", "T", "A", "C"),
        help="library base fractions at this cycle (default: uniform)",
    )
    s.add_argument(
        "--nuclei-area",
        type=int,
        nargs=2,
        default=[20, 700],
        metavar=("MIN", "MAX"),
        help="nuclei area limits in px; 20 700 for 4x, 150 4000 for 10x",
    )
    s.add_argument("--min-nuclei", type=int, default=500, help="skip fields with fewer nuclei")
    s.add_argument(
        "--position-correct",
        action="store_true",
        help="divide out the across-field drift of T/G and C/A before call_reads (brieflow #356)",
    )
    s.add_argument("--jobs", type=int, default=1)
    s.set_defaults(func=cmd_score)
    k = sub.add_parser("check", help="preflight: segmentation, saturation, focus, spot density")
    k.add_argument("--acq", required=True)
    k.add_argument("--out")
    k.add_argument("--wells", nargs="+")
    k.add_argument("--fields", type=int, default=4)
    k.add_argument("--crop", type=int)
    k.add_argument("--reads-per-nucleus", type=float, default=0.5)
    k.add_argument("--nuclei-area", type=int, nargs=2, default=[20, 700], metavar=("MIN", "MAX"))
    k.add_argument("--jobs", type=int, default=1)
    k.set_defaults(func=cmd_check)
    o = sub.add_parser(
        "optimize", help="one-cycle SBS readout: rank acquisitions by post-unmixing effective SNR"
    )
    o.add_argument("--acq", required=True, nargs="+", help="one acquisition (preflight) or several")
    o.add_argument("--out")
    o.add_argument("--wells", nargs="+")
    o.add_argument("--fields", type=int, default=4)
    o.add_argument("--crop", type=int)
    o.add_argument("--nuclei-area", type=int, nargs=2, default=[20, 700], metavar=("MIN", "MAX"))
    o.add_argument("--jobs", type=int, default=1)
    o.set_defaults(func=cmd_optimize)
    op = sub.add_parser(
        "optimize-phenotype",
        help="phenotype preflight/optimizer: brieflow segmentation + compartment SNR across channels",
    )
    op.add_argument(
        "--acq", required=True, nargs="+", help="one acquisition (preflight) or several"
    )
    op.add_argument("--out")
    op.add_argument(
        "--channels", nargs="+", help="channel names (default: auto-discover from tiffs)"
    )
    op.add_argument("--dapi-channel", default="DAPI", help="nuclear stain channel name")
    op.add_argument(
        "--cyto-channel",
        help="cytoplasm/cell stain channel for brieflow segment_cells (default: first non-DAPI channel)",
    )
    op.add_argument("--wells", nargs="+")
    op.add_argument("--fields", type=int, default=4)
    op.add_argument("--crop", type=int)
    op.add_argument("--nuclei-area", type=int, nargs=2, default=[20, 700], metavar=("MIN", "MAX"))
    op.add_argument("--jobs", type=int, default=1)
    op.set_defaults(func=cmd_optimize_phenotype)
    r = sub.add_parser(
        "report",
        help="existing acquisition: spots and reads per nucleus (SBS), or segmentation (phenotype)",
    )
    r.add_argument("acq", help="acquisition folder (the one holding `0/`)")
    r.add_argument("--kind", choices=["auto", "sbs", "phenotype"], default="auto")
    r.add_argument("--out")
    r.add_argument("--wells", nargs="+")
    r.add_argument("--fields", type=int, default=4, help="fields to sample across the run")
    r.add_argument("--crop", type=int)
    r.add_argument(
        "--nuclei-area",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="nucleus area limits in px (default: scaled from 20-700 at 4x by the objective)",
    )
    r.add_argument("--channels", nargs="+", help="phenotype channels (default: all found)")
    r.add_argument("--dapi-channel", default="DAPI")
    r.add_argument("--cyto-channel", help="phenotype cell stain; adds cell segmentation")
    r.add_argument("--threshold-peaks", type=float, default=200.0)
    r.add_argument("--method", default="percentile", choices=["percentile", "median"])
    r.add_argument(
        "--expected-mix",
        type=float,
        nargs=4,
        metavar=("G", "T", "A", "C"),
        help="expected base fractions at this cycle (default: uniform)",
    )
    r.add_argument("--jobs", type=int, default=1)
    r.set_defaults(func=cmd_report)
    c = sub.add_parser("compare", help="tabulate several scored acquisitions")
    c.add_argument("dirs", nargs="+")
    c.add_argument(
        "--bright-density",
        type=float,
        default=0.1,
        help="density_sweep entry to show as the bright-spot columns",
    )
    c.set_defaults(func=cmd_compare)
    p = sub.add_parser("pair", help="before/after same-base test across one chemistry cycle")
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--wells", nargs="+")
    p.add_argument("--fields", type=int)
    p.add_argument("--crop", type=int, help="centre crop in px for fast cycle checks")
    p.add_argument("--threshold-peaks", type=float, default=200)
    p.add_argument("--peak-width", type=int, default=10)
    p.add_argument("--method", default="percentile", choices=["percentile", "median"])
    p.add_argument("--nuclei-area", type=int, nargs=2, default=[20, 700], metavar=("MIN", "MAX"))
    p.add_argument(
        "--library-same",
        type=float,
        help="library fraction with the same base at these two positions, for reference",
    )
    p.add_argument("--jobs", type=int, default=1)
    p.set_defaults(func=cmd_pair)
    u = sub.add_parser("ui", help="launch the local Squid Optical Optimizer web UI")
    u.add_argument("--host", default="127.0.0.1", help="bind host (use 0.0.0.0 for LAN/SSH)")
    u.add_argument("--port", type=int, default=8765, help="port to serve on")
    u.add_argument("--no-browser", action="store_true", help="do not auto-open browser tab")
    u.set_defaults(func=cmd_ui)

    lv = sub.add_parser("live", help="headless live Squid auto-optimization over TCP")
    lv.add_argument("--out", required=True, help="output folder for iterations and summary")
    lv.add_argument("--mode", choices=["sbs", "phenotype"], default="sbs")
    lv.add_argument("--specs", help="JSON file of starting channel specs (default: 4x SBS)")
    lv.add_argument("--positions", help="JSON file of fixed (x, y) mm stage positions")
    lv.add_argument("--fields", type=int, default=4)
    lv.add_argument("--step-mm", type=float, default=2.0)
    lv.add_argument("--max-iters", type=int, default=4)
    lv.add_argument("--target-snr", type=float, default=12.0)
    lv.add_argument("--max-exposure-ms", type=float, default=1000.0)
    lv.add_argument("--nuclei-area", type=int, nargs=2, default=[20, 700], metavar=("MIN", "MAX"))
    lv.add_argument("--dapi-channel", default="DAPI")
    lv.add_argument("--cyto-channel")
    lv.add_argument("--no-preflight", action="store_true")
    lv.add_argument("--host", default="127.0.0.1")
    lv.add_argument("--port", type=int, default=5050)
    lv.set_defaults(func=cmd_live)

    hc = sub.add_parser("hillclimb", help="resumable zero-dependency hillclimb on Squid settings")
    hc.add_argument("--out", required=True, help="run directory (stores append-only trials.jsonl)")
    hc.add_argument("--mode", choices=["sbs", "phenotype"], default="sbs")
    hc.add_argument("--specs", help="JSON file of starting channel specs (default: 4x SBS)")
    hc.add_argument("--positions", help="JSON file of fixed (x, y) mm stage positions")
    hc.add_argument("--fields", type=int, default=4)
    hc.add_argument("--step-mm", type=float, default=2.0)
    hc.add_argument("--max-trials", type=int, default=12)
    hc.add_argument("--ref-interval", type=int, default=4)
    hc.add_argument("--target-snr", type=float, default=15.0)
    hc.add_argument("--min-exposure-ms", type=float, default=150.0)
    hc.add_argument("--max-exposure-ms", type=float, default=1000.0)
    hc.add_argument("--nuclei-area", type=int, nargs=2, default=[20, 700], metavar=("MIN", "MAX"))
    hc.add_argument("--dapi-channel", default="DAPI")
    hc.add_argument("--cyto-channel")
    hc.add_argument("--host", default="127.0.0.1")
    hc.add_argument("--port", type=int, default=5050)
    hc.set_defaults(func=cmd_hillclimb)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
