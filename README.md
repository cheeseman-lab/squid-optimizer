# squid-optimizer

Checks one round of Squid imaging with brieflow's own functions and no ground truth. Three uses:

- `report` / `pair`: on existing acquisitions, give a calibrated **PASS / WARN / FAIL** verdict on
  single-round spot density, post-unmixing SNR (`min_eff_snr`), focus, saturation, and cycle-to-cycle
  chemistry cycling (`pair`).
- `optimize`, `optimize-phenotype`, `ui`: compare imaging settings, on saved folders or live on the
  scope, under the locked `sbs_v1` / `phenotype_v1` objective contract.
- `live`, `hillclimb`: headless live auto-optimization and resumable zero-dependency hillclimbing
  over Squid's TCP server (respecting the ~150 ms software-trigger floor and never modifying saved
  channel profiles).

For SBS it runs the brieflow functions (`log_filter`, `compute_standard_deviation`, `find_peaks`,
`max_filter`, `extract_bases`, `call_reads`) on DAPI + G/T/A/C images. The repo was called
`squid-sbs-score` until 2026-12-29.

Read `HANDOFF.md` first: it has what is already known about this scope, the baseline numbers, and
answers to the questions the scope session asked.

## Setup

Needs a `brieflow` checkout (`v1.5.3` recommended, which includes the float unmixing fix in
`call_reads.py`; `v1.5.1+` is also supported) and its Python dependencies (`numpy`, `pandas`,
`scipy`, `scikit-image`, `scikit-learn`, `tifffile`, `matplotlib`, `pyarrow`).

```bash
git clone https://github.com/cheeseman-lab/brieflow
export BRIEFLOW_WORKFLOW=$PWD/brieflow/workflow
pip install -e /path/to/squid-optimizer
```

If `BRIEFLOW_WORKFLOW` is unset, `squid-optimizer` also checks `./brieflow/workflow` and
`../brieflow/workflow`.

## Use

Report on an acquisition that already exists (the quickest way to ask "are there enough spots per
cell" or "does this segment"). It samples a few fields from the middle of the wells, detects an SBS
or phenotype round from the channel names, reads the objective from `acquisition parameters.json`
and prints a summary with WARN lines:

```bash
python -m squid_optimizer.cli report <acquisition folder> --fields 4 --jobs 4 --out out/<name>
```

For an SBS round: PASS/WARN/FAIL verdict under the locked `sbs_v1` gates (`min_eff_snr`, `cond_W`,
focus, saturation, base-mix starvation, and read yield), plus nuclei per field, fraction of nuclei
with a read and reads per nucleus at `threshold_peaks` 200 (configurable via `--threshold-peaks`
and `--expected-mix`), candidate spots per nucleus, within-nucleus concordance (`nucleus_kappa`),
called base mix, and per-base signal-to-noise before and after brieflow's unmixing. For a phenotype
round (z-stacks are max-projected): PASS/WARN/FAIL verdict, nuclei per field, nucleus area, focus,
saturation and the share of the camera range each channel uses; `--cyto-channel <name>` adds
brieflow's watershed cell segmentation on that stain.

Headless live optimization or resumable zero-dependency hillclimbing on the scope computer (with
Squid GUI TCP server on `127.0.0.1:5050` and `Enable MCP Python Exec` enabled):

```bash
python -m squid_optimizer.cli live --mode sbs --out out/live_sbs --fields 4 --max-iters 4
python -m squid_optimizer.cli hillclimb --mode sbs --out out/hc_sbs --fields 4 --max-trials 12 --ref-interval 4
```

`hillclimb` writes an append-only `trials.jsonl`, `best.json`, `summary.md`, and
`recommended_settings.txt`, re-images the baseline every `--ref-interval` trials to track focus
drift and repeat noise, and resumes cleanly if restarted. Neither `live` nor `hillclimb` modifies
saved Squid channel profiles.


Check a few fields before committing to a run (nuclei, segmentation threshold, focus, saturation,
spots per nucleus; prints a WARN line per broken field):

```bash
python -m squid_optimizer.cli check --acq <acquisition folder> --fields 4 --jobs 4
```

Rank settings from one cycle, or preflight a single acquisition (`optimize`). It measures each base
channel's signal-to-noise at brieflow-detected spots and predicts correct calls per nucleus and C
accuracy with a model fitted against Nikon ground truth (plate 4, cycle 15; see `SCOPE.md`). On
settings held out of the fit it ranks correct calls per nucleus at Spearman 0.8; it does not see
G/T confusion, which is optical on this scope. Saturated acquisitions are ranked last.

```bash
python -m squid_optimizer.cli optimize --acq <acq A> <acq B> <acq C> --fields 4 --jobs 4
```

Score a saved Squid acquisition (`<acq>/0/<well>_<fov>_0_<DAPI|MiSeq_G|T|A|C>.tiff`):

```bash
python -m squid_optimizer.cli score --acq <acquisition folder> --out out/<name> --fields 8 --jobs 4
python -m squid_optimizer.cli compare out/*          # one row per run, best first
sbatch run_score.sbatch score --acq <acquisition folder> --out out/<name> --fields 8   # on Slurm
python -m squid_optimizer.cli pair --before <acq cycle N> --after <acq cycle N+1> --out out/<name> --fields 8
```

Score images held in memory, straight from the camera:

```python
from squid_optimizer.api import score_images
result = score_images([field1, field2, field3])   # each (5, I, J): DAPI, G, T, A, C
result["score"], result["GT_ashman_d"], result["AC_ashman_d"], result["frac_nuclei_with_read"]
```

At 10x pass `--nuclei-area 150 4000` (CLI) or `nuclei_area_min=150, nuclei_area_max=4000` (API).
The defaults are for 4x.

Outputs in `--out`: `score.json` (everything), `fields.tsv` (one row per field), `reads.parquet`
(every called read with its four intensities), `ratios.png` (the two log-ratio histograms; look at
this, it shows at a glance whether there are two populations).

## What the numbers mean

| Field | Meaning | Good |
|---|---|---|
| `score` | min of `GT_ashman_d` and `AC_ashman_d`; the headline number | above 2 |
| `GT_ashman_d`, `AC_ashman_d` | separation of the two dye populations in log2(G/T) or log2(A/C) at spots called as either base. sqrt(2)·\|μ1−μ2\| / sqrt(σ1²+σ2²) from a two-Gaussian fit | above 2 is resolved; below 1.5 overlaps |
| `GT_overlap`, `AC_overlap` | expected miscall rate between the two bases, from the same fit | near 0 |
| `q_median` | median brieflow quality (from the top two channels after `call_reads` normalization) | higher |
| `frac_nuclei_with_read` | nuclei with at least one read | higher |
| `mix_G/T/A/C` | fraction of reads called each base | near the library mix |
| `threshold_peaks_median` | the `threshold_peaks` that gives the matched read density | context only |
| `flags` | `saturated`, `base_mix_skewed`, `too_few_spots_for_target_density` | empty |

`density_sweep` in `score.json` repeats the score at 0.05, 0.1, 0.25 and 0.5 reads per nucleus.
The low densities keep only the brightest spots and show whether the dyes separate at all; when the
0.5 score is near 0 but the 0.1 score is high, the spots are too dim for the target density (noise
peaks are being called), which points at signal, not the filters. `compare` shows the 0.1 entry as
`GT_d@0.1` and `AC_d@0.1`.

The headline score is computed at a **matched read density** (default 0.5 reads per nucleus, the
brightest peaks). Exposure and laser power rescale the peak image, so a fixed `threshold_peaks` is
not comparable between settings; the same number of reads per nucleus is. `threshold_sweep` in
`score.json` gives the fixed-threshold view (100, 200, 400, 800) as well.

## Rules for using it in an optimization loop

1. Rank settings on `score`. Treat `frac_nuclei_with_read`, base mix and `flags` as constraints
   that must not get worse, not as things to maximize.
2. An even base mix is not evidence of good calls: noise also gives an even mix.
3. Reject any setting flagged `saturated`. Clipped spots look well separated.
4. Use at least 3–4 fields per setting and compare `score_field_median`, because fields differ in
   cell density and focus.
5. Re-image a fixed reference setting every few iterations. If its score drifts, the change is the
   sample or focus, not the setting.
6. Move to a fresh position for each setting to avoid scoring bleached spots.
7. A winner on this score still needs one multi-cycle run before it is trusted for a screen.

## Limits

- The nuclei threshold is Otsu on DAPI clipped at its 99.9th percentile. Unclipped, saturated debris
  pulled it to 24,501 on one Squid field and segmented 1 nucleus.
- Nuclei come from brieflow's watershed, not cellpose (cellpose takes about an hour per 4168² tile
  on CPU). Good enough for counting reads per nucleus, not for final analysis.
- One cycle only: there is no alignment and no barcode mapping.
- The separation score looks at reads that were called G or T (or A or C). A base whose spots are
  too dim to be detected at all lowers `mix_*` and `frac_nuclei_with_read`, not the separation.
