"""Additional experiments with the published frozen learning rates."""
from dataclasses import asdict
from itertools import product

import numpy as np
import pandas as pd
import torch
from .config import final_intervals, Interval
from .data import ChannelScaler, DataBundle, build_final_bundle, make_windows
from .experiment import grouped_metrics, neural_predictions
from .extensions import network
from .fit import fit
from .metrics import reference_standard_deviation
from .models import AdaptiveTimesNetTCN, TCNForecaster
from .protocol import Job, protocol_details, make_bundle
from .storage import digest, run_lock, save_state, valid_completion, write_json
from .training import set_reproducibility

GATE, FIXED = "timesnet_tcn_gate", "timesnet_tcn_fixed"
A = ("static", "candidate", "detached")
B = ("tcn", "timesnet", FIXED, GATE, "dlinear", "moderntcn", "static")
SEEDS = range(42, 52)


def local_bundle(data, cfg, target_condition):
    ids = (target_condition,)
    train, val, test = final_intervals(cfg)
    scaler = ChannelScaler.fit(data, ids, train)

    def windows(span):
        return make_windows(data[target_condition], scaler,
                            context_length=cfg["context_length"],
                            prediction_length=cfg["prediction_length"], target_interval=span)

    return DataBundle(scaler, windows(train), windows(val), windows(test),
                      ids, ids, target_condition, train, val, test,
                      ((target_condition, train),), ((target_condition, val),))


def check_split(bundle, target, case):
    expected = (1, 2, 3, 4) if case == "global" else (target,)
    if bundle.scaler.fit_conditions != expected or bundle.evaluation_condition != target:
        raise ValueError("Wrong scaler or target")
    for w, ids, first, stop in [(bundle.train, expected, 160, 1121),
                                (bundle.validation, expected, 1200, 1281),
                                (bundle.evaluation, (target,), 1360, 1521)]:
        if set(w.condition_ids) != set(ids):
            raise ValueError("Wrong window conditions")
        for i in ids:
            np.testing.assert_array_equal(w.origins[w.condition_ids == i], np.arange(first, stop))
        np.testing.assert_array_equal(w.target_indices, w.origins[:, None] + np.arange(80))


TWIN = "tcn_tcn_gate"
CASES = {"E-C": ("only_320", "only_640", "only_960", "only_1200"),
         "E-D": ("local", "global")}
NEW = {"E-C": ("dlinear", "moderntcn"), "E-D": (TWIN,)}


class TwinGate(torch.nn.Module):
    """Use the original gate's history features and fusion, with two TCNs."""
    _history_stats = AdaptiveTimesNetTCN._history_stats

    def __init__(self, cfg):
        super().__init__()
        p = cfg["models"][GATE]
        self.context_length, self.horizon, self.input_size = 160, 80, 2
        def branch():
            return TCNForecaster(160, 80, 2, channels=p["tcn_channels"], levels=p["tcn_levels"],
                                 kernel_size=p["tcn_kernel_size"], dropout=p["tcn_dropout"])
        self.tcn_a, self.tcn_b = branch(), branch()
        # Reuse the original gate constructor without initializing a TimesNet.
        self.gate = AdaptiveTimesNetTCN(timesnet_branch=self.tcn_a, tcn_branch=self.tcn_b,
                                       context_length=160, horizon=80, input_size=2,
                                       gate_hidden=p["gate_hidden"], gate_dropout=p["gate_dropout"]).gate

    @property
    def timesnet_branch(self):
        # Compatibility alias for the original forward_components implementation only.
        return self.tcn_a

    @property
    def tcn_branch(self):
        return self.tcn_b

    forward_components = AdaptiveTimesNetTCN.forward_components
    forward = AdaptiveTimesNetTCN.forward


def construct(name, cfg, rates):
    if name != TWIN:
        return network(name, cfg, rates[name])
    p = cfg["models"][GATE]
    groups = dict(tcn_a=p["tcn_learning_rate"], tcn_b=p["tcn_learning_rate"],
                  gate=p["gate_learning_rate"])
    params = {k: v for k, v in p.items() if k.startswith(("tcn_", "gate_"))
              or k in ("learning_rate", "weight_decay")}
    model = TwinGate(cfg)
    pairs = list(zip(model.tcn_a.parameters(), model.tcn_b.parameters()))
    if any(a.data_ptr() == b.data_ptr() for a, b in pairs) or all(torch.equal(a,b) for a,b in pairs):
        raise RuntimeError("TCNs must have independent weights and initializations")
    return model, params, groups


def settings_for(stage, cfg, smoke=False):
    settings = cfg["training"].copy()
    if stage == "E-C":
        settings["epochs"] = cfg["revision"]["budget_fixed_epochs"]
    if smoke:
        settings.update(epochs=1, steps_per_epoch=1)
    return settings


def c3_prefix(cfg, data, n):
    train, test = Interval(0, n), Interval(1360, 1600)
    scaler = ChannelScaler.fit(data, (3,), train)
    def windows(span):
        return make_windows(data[3], scaler, context_length=cfg["context_length"],
                            prediction_length=cfg["prediction_length"], target_interval=span)
    bundle = DataBundle(scaler, windows(train), None, windows(test), (3,), (), 3,
                        train, Interval(0, 0), test, ((3, train),), (), n)
    for w, start, stop in [(bundle.train, 160, n-79), (bundle.evaluation, 1360, 1521)]:
        np.testing.assert_array_equal(w.origins, np.arange(start, stop))
        np.testing.assert_array_equal(w.target_indices, w.origins[:, None] + np.arange(80))
        if not np.all(w.condition_ids == 3):
            raise ValueError("Non-C3 data in E-E")
    np.testing.assert_allclose(scaler.mean, data[3].values[:n].mean(0))
    np.testing.assert_allclose(scaler.std, data[3].values[:n].std(0))
    return bundle


def run_one(job, bundle, data, root, version, device):
    folder = job.location(root)
    with run_lock(folder):
        if valid_completion(folder):
            print("verified skip", flush=True)
            return
        cfg = version["configuration"]
        settings = cfg["training"].copy()
        if version["profile"] == "smoke":
            settings.update(epochs=1, steps_per_epoch=1)
        if job.experiment in ("E-C", "E-E") and version["profile"] == "formal":
            settings["epochs"] = cfg["revision"]["budget_fixed_epochs"]
        target = bundle.evaluation_condition
        split = dict(protocol_details(bundle), target_condition=target)
        lr = version["frozen_lr"].get(job.model)
        write_json(folder / "config.json", dict(version, job=asdict(job), split=split,
                                                training=settings, baseline_lr=lr))
        write_json(folder / "scaler.json", bundle.scaler.to_dict())
        set_reproducibility(job.seed)
        if job.model == TWIN:
            model, params, groups = construct(TWIN, cfg, {})
        else:
            model, params, groups = network(job.model, cfg, lr)
        history, summary = fit(model, bundle.train, bundle.validation, settings, params, groups,
                               job.seed, device, folder, variant=job.model)
        history.to_csv(folder / "training_history.csv", index=False)
        save_state(folder / "checkpoint.pt", dict(model=job.model, state_dict=model.state_dict(),
                                                  parameters=params))
        w, scaler = bundle.evaluation, bundle.scaler
        parts = neural_predictions(model, w.x, device)
        pred = parts[0]
        condition = data[target]
        span = bundle.evaluation_interval
        ref = reference_standard_deviation(condition, span.start, span.end)
        truth = scaler.inverse_transform(w.y)
        np.testing.assert_allclose(truth, condition.values[w.target_indices], rtol=1e-5, atol=1e-6)
        if pred.shape != (161, 80, 2) or not np.isfinite(pred).all():
            raise ValueError("Invalid predictions")
        index = dict(condition=w.condition_ids, origin_index=w.origins, target_index=w.target_indices,
                     origin_time_s=condition.time_s[w.origins], target_time_s=condition.time_s[w.target_indices],
                     history_index=w.origins[:, None] + np.arange(-160, 0),
                     channels=["pitch", "heave"], units=["degree", "mm"])
        np.savez_compressed(folder / "predictions.npz", true=truth,
                            prediction=scaler.inverse_transform(pred), **index)
        if len(parts) == 4:
            _, a, b, g = parts
            np.testing.assert_allclose(pred, g*a + (1-g)*b, rtol=1e-5, atol=1e-6)
            names = ("tcn_a", "tcn_b") if job.model == TWIN else ("timesnet", "tcn")
            np.savez_compressed(folder / "gate_weights.npz", **{names[0]+"_weight":g}, **index)
            outputs = {key: scaler.inverse_transform(val) for key,val in zip(names,(a,b))}
            np.savez_compressed(folder / "branch_predictions.npz", **outputs, **index)
            pd.concat([grouped_metrics(w, v, scaler, ref).assign(branch=k)
                       for k,v in zip(names,(a,b))]).to_csv(folder / "branch_metrics.csv",index=False)
        metrics = grouped_metrics(w, pred, scaler, ref)
        metrics.to_csv(folder / "metrics.csv", index=False)
        score = float(metrics.macro_nrmse.iloc[0])
        write_json(folder / "training_summary.json", dict(summary, macro_nrmse=score,
                                                          evaluation_reference_sd=ref.tolist()))
        files = {p.name: digest(p) for p in folder.iterdir() if p.is_file()
                 and p.name not in {".lock", "resume.pt", "complete.json"} and p.suffix != ".tmp"}
        write_json(folder / "complete.json", dict(files=files, job=asdict(job), profile=version["profile"]))
        (folder / "resume.pt").unlink(missing_ok=True)
        print(f"DONE Macro-NRMSE={score:.6f}", flush=True)



def jobs():
    plans = {"E-A": (["local","global"], A), "E-B": (["local"], B),
             "E-C": (CASES["E-C"], NEW["E-C"]), "E-D": (CASES["E-D"], NEW["E-D"]),
             "E-E": (CASES["E-C"], B[:-1])}
    for stage,(cases,models) in plans.items():
        for case,model,seed in product(cases,models,SEEDS):
            yield Job(stage,case,model,seed)

def prepare(job,cfg,data):
    if job.experiment == "E-E":
        return c3_prefix(cfg,data,int(job.case.split("_")[1]))
    if job.experiment == "E-C":
        return make_bundle(cfg,data,Job("E",job.case,job.model,job.seed))
    target = 3 if job.experiment=="E-B" else 4
    b = local_bundle(data,cfg,3) if target==3 else build_final_bundle(data,cfg,job.case)
    check_split(b,target,job.case)
    return b
