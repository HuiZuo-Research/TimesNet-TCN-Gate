# Joint pitch and heave forecasting with TimesNet–TCN–Gate

This repository accompanies the manuscript **Ultra-Short-Term Joint Prediction of Ship Pitch and Heave Motions in Regular Head Waves Using Adaptive TimesNet–TCN Gated Fusion**.

It contains the model implementations, training and evaluation code, configuration files and zero-based target indices for a model-scale DTMB 5512 study in regular head waves. It includes no measured or standardized time series, trained weights or recorded predictions. Numerical replication requires separate authorized access to the experimental workbook. The demonstration generates synthetic inputs in memory.

## Quick start without measured data

Run the commands below from the repository root in a fresh Python environment. The first three Python commands after installation work without the experimental workbook. The demo is the quickest way to check the code and the published split indices.


Use Python 3.12. The reference CPU environment used PyTorch 2.5.1 with two threads. The package versions in `requirements-tested.txt` record that environment. `requirements.txt` lists broader dependency ranges. For the optional plotting scripts also install Matplotlib and provide Times New Roman for matching typography.

```bash
python -m pip install -r requirements-tested.txt
python demo.py
python run.py list --experiment B --case local --model Gate --seed 42
python run_controls.py --list --experiment E-B --case local --seed 42
```

The demo checks the origin indices, the shapes of neural and classical forecasts, and a single optimizer update. Its synthetic values have no experimental interpretation.

## Experimental data interface

Place an authorized copy at `data/raw/records.xlsx` or set the environment variable `OE_WORKBOOK` to its absolute path. Keep the same path and environment across training and export. The source experiments were conducted at IIHR, University of Iowa, and are described by Irvine et al. (2008). The study uses time histories supplied by previous investigators. See the dataset documentation listed in the manuscript for provenance. The source records are excluded from this distribution.

The loader expects worksheet `c1`, 6,400 rows in four contiguous groups C1 through C4, 1,600 samples each. Required columns are `t` (seconds, starting at zero in each group with spacing 0.0125), `pitch` (degrees), `z` (heave in millimetres) and `wave` (elevation in millimetres for retrospective diagnostics). Only pitch and heave go into model histories. The reference SHA-256 in `config/revision.json` checks the exact input workbook. If you have a separately authorized reformatted workbook, verify the schema, units, ordering and provenance first, then set the field `sha256` to its digest for your own experiment. Different file hashes do not establish measurement equivalence. Keep all data and generated artifacts outside version control.

```bash
python run.py audit --device cpu
python validate.py
python run.py run --profile smoke --experiment B --case local --model Gate --seed 42 --device cpu
python run_controls.py --experiment E-B --case local --model static --seed 42 --profile smoke
python run.py export --profile smoke --device cpu
```

Each smoke job shown above uses one epoch with one optimizer update. To train the proposed model for one formal run on C4, use the following command.

```bash
python run.py run --experiment B --case local --model Gate --seed 42 --device cpu
```

Formal runs use seeds 42 through 51, except for deterministic history methods and baseline tuning. Validation may stop a run early. A full CPU experiment matrix can take considerable time. For all main jobs and controls, execute the following from this directory.

```bash
python run.py run --device cpu
python run_controls.py
python benchmark.py --device cpu
python run.py export --device cpu
python diagnostics.py
python fixed_frequency.py
```

The base and additional runners share the version directory in `runs/formal/` for the same configuration, environment and CPU setting. Rerun export after additional jobs. Smoke runs have their own directory. Resume only from checkpoints generated in your own trusted workspace. Generated files include physical observations and metadata. Do not distribute the populated working tree.

## Splits and experiments

`config/original.json` defines the core architecture and intervals. `config/revision.json` defines the active seeds, baseline settings and extra frozen learning rates. `config/split_indices.json` lists each valid first-target index o, relative to the start of a condition. For target interval [a,b), the history is [o−160,o) and the target is [o,o+80). Origins range from max(a,160) through b−80 inclusive. Training statistics are estimated on the permitted raw training intervals. Test standard deviations are used for scoring only.

- A and C use C4 prefixes ending at 720, 960 and 1200 with the next 160 points for validation. Each yields 81 validation windows. Stacking reserves the last 160 training points for calibration.
- B evaluates the four core models under Local, Global and source-only Cross training. Local uses C4, Global uses C1–C4 and Cross uses C1–C3 for fitting, validation and scaling. The final split is [0,1200), [1200,1360), [1360,1600), yielding 961, 81 and 161 windows per condition. The C4 test is shared.
- D covers period repeat, history-fitted harmonic regression and direct AR, plus DLinear, GRU and a compact single-stage ModernTCN. The learned baselines use a two-rate E1 search with tuning seed 42. The fixed-frequency harmonic diagnostic uses a full-record frequency estimate and is separate from history-only forecasts.
- E uses `original_N` for source-validation early stopping (Table 14). Zero budget in Table 14 reuses B/Cross. `joint_N` and `only_N` take 900 updates and retain final weights (Table 15). Use positive budgets 320, 640, 960 and 1200 for that comparison. The separate fixed-length `joint_0` is outside Table 14.
- E-A adds static, candidate-only and detached gates on C4. E-B is the seven-model C3 Local comparison including static weights. E-C adds DLinear and ModernTCN to C4-only budgets. E-D implements the two-TCN control. E-E covers the six-model C3-only budgets. The portable runner uses the frozen E1 rates for DLinear (0.001) and ModernTCN (0.0003) and requires no archived run folder.

## Evaluation

`run.py export` generates per-seed metrics, per-step metrics, summary statistics, weighted branch diagnostics and paired comparisons for complete families in the selected run. `Paired_R2.csv` uses a minus b, 95% t intervals, exact two-sided sign flips of ten seed differences and within-family Holm adjustments. E1 averages folds within seed. Each family label identifies its comparison set. The file also contains adjusted p-values for exploratory comparisons. Seeds quantify training variation on fixed blocks. Overlapping windows are dependent. The export is an analysis aid and does not typeset the paper.

### Finding manuscript comparisons

After a full run, open `tables/Paired_R2.csv` under the formal version directory. The `family` column links the exported tests to the manuscript.

| Manuscript | Family label in the export |
| --- | --- |
| Table 8 | `T8 three-fold mean` |
| Table 14 | `T14 across budgets` and `T14 at 1200` |
| Table 15 | `T15 N` for each positive budget N |
| Table B1 | `B1 weights` and `B1 branches` with the training setting |
| Table B2 | `B2 fold1`, `B2 fold2`, `B2 fold3`, `B2 local` and `B2 global` |
| Table B3 | `B3 only N` and `B3 joint N` |
| Table B4 | `T9-10 local`, `T9-10 global` and `T16 C3` |

For Table B4, the difference is the competing model's Macro-NRMSE minus the gated model's Macro-NRMSE. Holm adjustment is applied separately to the six comparisons in each of the three settings. Partial runs can leave a family empty until all its required models and seeds are complete.

### Timing and plots

`benchmark.py` separately times in-memory histories through inverse scaling on the base run, excluding acquisition and file I/O. The additional training jobs are excluded from that timer. `diagnostics.py` recovers the full-record wave frequencies. For step-wise Figures 7–9, after running the A and B jobs, export and diagnostics, pass the printed formal version folder to the plotting script.

```bash
python -m pip install matplotlib
python plots/make_figs_7_9_r2.py --run runs/formal/VERSION
```

Replace VERSION by the folder name reported on your machine. The two reference curves use persistence and the RMS of the full-record motion above three times the encounter frequency, with the latter used only for retrospective comparison. Further details on the experimental data and design are in the accompanying manuscript.

The models follow TimesNet (Wu et al., 2023), temporal convolutional networks (Bai et al., 2018), DLinear (Zeng et al., 2023) and ModernTCN (Luo and Wang, 2024). The DLinear and ModernTCN implementations adapt these architectures to two input channels and direct 80-step forecasting.

## License and acknowledgements

This code is released under the MIT License (see `LICENSE`). The TimesNet branch (`InceptionBlockV1`, `fft_periods` and `TimesBlock` in `core/models.py`) is adapted from Time-Series-Library (https://github.com/thuml/Time-Series-Library), Copyright (c) 2021 THUML @ Tsinghua University, MIT License. The original copyright and permission notice is reproduced in `THIRD_PARTY_NOTICES.md`. We thank the authors of Time-Series-Library for making their implementation available.
