"""Step-wise evaluation figures for the DTMB 5512 study."""
import argparse
import os
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from core.protocol import checked_data, configuration
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.signal import periodogram

from oe_style import CM, COL, FS, HLAB, LEADS9, MK, MODELS, NAMES, R2, SHADE, SHADE_LINE, hsteps, minor, title

LEADS = np.arange(1, 81)
WORD_WIDTH_CM = 14.65
TARGETS = ("pitch", "heave")
INTERVALS = {"fold1": (720, 880), "fold2": (960, 1120), "fold3": (1200, 1360),
             "local": (1360, 1600), "global": (1360, 1600)}
BASELINE = dict(color="#4D4D4D", ls=(0, (4.5, 2.5)), lw=1.15, zorder=8)
HF = dict(color="#754590", ls=(0, (1, 1.6)), lw=1.25, zorder=9)
LS = {"timesnet": (0, (4, 2))}
LW = {"tcn": 1.0, "timesnet": 1.1, "timesnet_tcn_fixed": 1.0, "timesnet_tcn_gate": 1.3}
ALPHA = {"tcn": 0.18, "timesnet": 0.14, "timesnet_tcn_fixed": 0.18, "timesnet_tcn_gate": 0.18}


def reference_curves(project, run):
    cfg = configuration()
    checked_data(cfg)
    df = pd.read_excel(project / cfg["data_file"], sheet_name=cfg["sheet_name"])
    df.columns = df.columns.str.strip()
    assert len(df) == 6400
    c4 = df.iloc[4800:][["pitch", "z"]].to_numpy(dtype=float)
    wave = pd.read_csv(project / "reports/Wave_record_diagnostics.csv").set_index("condition")
    fe = wave.at[4, "f_wave_fit_Hz"]
    freq, density = periodogram(c4, fs=80, window="hann", detrend="constant",
                                nfft=16 * len(c4), axis=0, scaling="density")
    hf_rms = np.sqrt(density[freq > 3 * fe].sum(axis=0) * (freq[1] - freq[0]))
    print("C4 high-frequency RMS (degrees, mm):", hf_rms)
    rows = []
    for case, (start, stop) in INTERVALS.items():
        origins = np.arange(start, stop - 80 + 1)
        observed = c4[origins[:, None] + LEADS - 1]
        last = c4[origins - 1, None, :]
        persistence_mse = ((observed - last) ** 2).mean(axis=0)
        variance = observed.var(axis=0, ddof=0)
        scale = c4[start:stop].std(axis=0, ddof=0)
        exp = "A" if case.startswith("fold") else "B"
        check = pd.read_csv(run / exp / case / "tcn/seed_0042/metrics.csv")
        check = check[check.lead_start.eq(check.lead_end)]
        for j, target in enumerate(TARGETS):
            ref = pd.DataFrame(dict(case=case, target=target, lead=LEADS,
                                    persistence_nrmse=np.sqrt(persistence_mse[:, j]) / scale[j],
                                    hf_nrmse=hf_rms[j] / scale[j],
                                    persistence_r2=1 - persistence_mse[:, j] / variance[:, j],
                                    hf_r2=1 - hf_rms[j] ** 2 / variance[:, j]))
            saved = check[check.target.eq(target)].sort_values("lead_start")
            np.testing.assert_array_equal(saved.lead_start, LEADS)
            for metric in ("persistence_nrmse", "persistence_r2"):
                np.testing.assert_allclose(ref[metric], saved[metric], atol=2e-6, rtol=2e-6)
            rows.append(ref)
    return pd.concat(rows, ignore_index=True)


def model_lines(axis, data, target, metric, models, development=False):
    # V3: average a seed's three development folds before taking its between-seed SD.
    for model in models:
        frame = data[data.model.eq(model) & data.target.eq(target)]
        assert not frame.duplicated(["case", "seed", "lead"]).any()
        fold_count = 3 if development else 1
        assert frame.groupby(["seed", "lead"]).size().eq(fold_count).all()
        scores = frame.groupby(["seed", "lead"])[metric].mean().unstack()
        np.testing.assert_array_equal(scores.index, np.arange(42, 52))
        np.testing.assert_array_equal(scores.columns, LEADS)
        assert np.isfinite(scores.to_numpy()).all()
        if development:
            scores = scores[LEADS9]
        x = scores.columns.to_numpy()
        mu, sd = scores.mean().to_numpy(), scores.std(ddof=1).to_numpy()
        high = np.minimum(mu + sd, 1) if metric == "r2" else mu + sd
        axis.fill_between(x, mu - sd, high, color=COL[model], alpha=ALPHA[model], lw=0, zorder=1)
        style = MK[model] if development else {"ls": LS.get(model, "-")}
        axis.plot(x, mu, lw=LW[model], color=COL[model], zorder=5 if model == MODELS[-1] else 3,
                  **style)


def refs(axis, curves, metric):
    axis.plot(curves.index, curves["persistence_" + metric], **BASELINE)
    axis.plot(curves.index, curves["hf_" + metric], **HF)


def detail(axis, data, curves, target, metric, models, limits, label, development=False):
    if development:
        axis.axvspan(60, 83, color=SHADE, lw=0, zorder=0)
        axis.axvline(60, color=SHADE_LINE, lw=0.8, ls=(0, (4, 2)), zorder=0.5)
    model_lines(axis, data, target, metric, models, development)
    refs(axis, curves, metric)
    hsteps(axis)
    title(axis, label)
    axis.set_ylabel(R2 if metric == "r2" else "NRMSE")
    axis.set_ylim(*limits)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], prune="upper" if metric=="nrmse" else None))
    minor(axis, x=False)
    axis.tick_params(labelbottom=False)


def overview(axis, curves, metric):
    # Separate range keeps all 80 baseline values visible, including the trough and recovery.
    refs(axis, curves, metric)
    hsteps(axis)
    axis.margins(y=.12)
    axis.set_ylabel("NRMSE (full)" if metric == "nrmse" else R2 + " (full)", fontsize=FS)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    axis.tick_params(labelsize=FS)
    axis.set_xlabel(HLAB)


def finish(fig, out, filename, development=False):
    handles = [Line2D([], [], color=COL[m], lw=LW[m],
                      **(MK[m] if development else {"ls": LS.get(m, "-")})) for m in MODELS]
    handles.extend([Line2D([], [], **BASELINE), Line2D([], [], **HF)])
    labels = [NAMES[m] for m in MODELS] + ["Persistence", "High-frequency reference"]
    fig.legend(handles, labels, loc="outside upper center", borderaxespad=.25,
               ncol=3, columnspacing=1.1, handlelength=2.0).get_frame().set_linewidth(.8)
    for ext in ("png", "pdf"):
        # Keep the canvas at its publication width, including the legend.
        fig.savefig(out / f"{filename}.{ext}", dpi=600, bbox_inches=None)
    plt.close(fig)


def fig7(data, references, out):
    data = data[data.experiment.eq("A")]
    average = references[references.case.str.startswith("fold")].groupby(["target", "lead"]).mean(numeric_only=True)
    fig, ax = plt.subplots(4, 2, figsize=(WORD_WIDTH_CM*CM, 15.3*CM), height_ratios=[2.6, 1, 2.6, 1],
                           layout="constrained")
    for col, target in enumerate(TARGETS):
        curves = average.loc[target]
        for j, metric in enumerate(("nrmse", "r2")):
            limits = [(0, .325), (0, .51)][col] if j == 0 else [(.88, 1.005), (.62, 1.012)][col]
            label = f"({'abcd'[2*j+col]}) {target.capitalize()} " + ("NRMSE" if j == 0 else R2)
            detail(ax[2*j, col], data, curves, target, metric, MODELS, limits, label, True)
            overview(ax[2*j+1, col], curves, metric)
    finish(fig, out, "Fig7_E1_key_steps_R2", True)


def fig8(data, references, out):
    fig, ax = plt.subplots(2, 2, figsize=(WORD_WIDTH_CM*CM, 8.4*CM), height_ratios=[2.8, 1], layout="constrained")
    for col, target in enumerate(TARGETS):
        curves = references[references.case.eq("local") & references.target.eq(target)].set_index("lead")
        detail(ax[0, col], data[data.experiment.eq("B") & data.case.eq("local")], curves, target,
               "r2", MODELS, (.80, 1.008), f"({'ab'[col]}) {target.capitalize()}")
        overview(ax[1, col], curves, "r2")
    finish(fig, out, "Fig8_stepwise_R2_local_R2")


def fig9(data, references, out):
    data = data[data.experiment.eq("B") & data.case.eq("global")]
    fig, ax = plt.subplots(3, 2, figsize=(WORD_WIDTH_CM*CM, 12.8*CM), height_ratios=[2.7, 2.7, 1], layout="constrained")
    for col, target in enumerate(TARGETS):
        curves = references[references.case.eq("global") & references.target.eq(target)].set_index("lead")
        detail(ax[0, col], data, curves, target, "r2", MODELS, (.50, 1.02),
               f"({'ab'[col]}) {target.capitalize()}, all four models")
        detail(ax[1, col], data, curves, target, "r2", [MODELS[i] for i in (0, 2, 3)],
               (.90, 1.004), f"({'cd'[col]}) {target.capitalize()}, excluding TimesNet")
        overview(ax[2, col], curves, "r2")
    finish(fig, out, "Fig9_stepwise_R2_global_R2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Formal result directory containing tables/")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"figures")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run = args.run
    args.project = Path(__file__).resolve().parents[1]
    models = pd.read_csv(run / "tables/Lead_by_seed.csv")
    references = reference_curves(args.project, run)
    for make in (fig7, fig8, fig9):
        make(models, references, args.out)
