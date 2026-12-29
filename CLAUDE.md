# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.

## Overview

Scores Squid SBS imaging with brieflow read calling and no ground truth, for tuning imaging
settings. Read `HANDOFF.md` before changing settings on the scope or interpreting a score, and
`README.md` for usage.

- `src/squid_optimizer/call.py`: single-cycle brieflow chain for one field
- `src/squid_optimizer/score.py`: separation, Q, read rate, base mix, nucleus concordance
- `src/squid_optimizer/pair.py`: before/after DAPI alignment + same-base/carryover test across one cycle
- `src/squid_optimizer/api.py`: `score_images` for arrays in memory
- `src/squid_optimizer/objective.py`: locked `sbs_v1` / `phenotype_v1` objective & PASS/WARN/FAIL gates
- `src/squid_optimizer/report.py`: `report`, calibrated one-round summary of an SBS or phenotype run
- `src/squid_optimizer/snr.py`: float64 post-unmixing effective SNR (`min_eff_snr`), behind `optimize`
- `src/squid_optimizer/phenotype.py`: phenotype segmentation and channel checks
- `src/squid_optimizer/hillclimb.py`: resumable zero-dependency hillclimbing loop + `SquidLiveEvaluator`
- `src/squid_optimizer/web/`: local web UI (`ui`) and TCP live-scope controller (`live_squid.py`)
- `src/squid_optimizer/cli.py`: `report`, `check`, `score`, `optimize`, `optimize-phenotype`,
  `compare`, `pair`, `live`, `hillclimb`, `ui`

## Development Setup

Use any Python 3.10+ environment with brieflow's dependencies installed:

```bash
export BRIEFLOW_WORKFLOW=/path/to/brieflow/workflow
export PYTHONPATH=src
```

`brieflow >= v1.5.3` is recommended (includes float unmixing in `call_reads.py`); `v1.5.1+` works.

## Rules

- Base calling goes through brieflow's `lib` functions. Do not write a custom caller.
- Scoring a full 4168² field takes about a minute of CPU and several GB; on the cluster run it with
  `sbatch run_score.sbatch ...`, not on the head node.
- Never use `/tmp`; write under `out/`.

## Code Style & Tests

```bash
ruff format src/ tests/
ruff check src/ tests/
BRIEFLOW_WORKFLOW=/path/to/brieflow/workflow PYTHONPATH=src python -m unittest discover -s tests -v
```

## Optimizing SBS settings on the scope (one cycle, no ground truth)

Workflow for a Claude Code session on the scope computer, with the squid-microscope MCP server and
python_exec enabled in the Squid GUI. `SCOPE.md` has the measurements behind each step.

1. Pick 4–6 fields in different wells. Image every candidate setting on the **same fields** (bleaching
   over ~13 frames was not measurable), one folder per setting, in the scorer layout
   `<base>/<setting>/0/<well>_<fov>_0_<DAPI|MiSeq_G|MiSeq_T|MiSeq_A|MiSeq_C>.tiff`.
2. Change settings only like this; `Microscope.set_exposure_time`, `set_illumination_intensity` and
   the MCP set-exposure / set-intensity tools are silently discarded:

   ```python
   cfg = live_controller.get_channel_by_name(objective_store.current_objective, "MiSeq C")
   cfg.exposure_time = 500.0          # also illumination_intensity, analog_gain, filter_position
   live_controller.set_microscope_mode(cfg)
   microscope._wait_for_microcontroller()
   img = microscope.acquire_image()
   microscope.save_image(img, f"{base}/{setting}/0/{well}_{fov}_0_MiSeq_C")
   ```

   Keep each python_exec call under ~25 s (about two fields), write flat loops, and finish with
   `live_controller.set_microscope_mode(<fresh DAPI channel>)` and `turn_off_illumination()`.
   Exposures below ~150 ms all behave like ~150 ms.
3. Start from G 300 / T 600 / A 100 / C 500 ms at 4x and vary one channel at a time. Do not raise G
   together with T.
4. `squid-optimizer check --acq <base>/<setting>` on the first setting, then
   `squid-optimizer optimize --acq <base>/*`. Follow its advice lines, re-image, repeat once or twice.
5. Report the settings; do not overwrite the saved channel profile unless asked. Confirm a winner
   against ground truth (`scripts/nikon_truth/`, if the plate was sequenced on the Nikon) or with a
   multi-cycle run before a screen.
