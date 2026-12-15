"""Turn the saved runs into metrics.json."""
import json
import random

import torch

from .fourier import (ablate_embedding, embedding_spectrum, key_frequencies, logit_components,
                      logits_and_neurons, loss_and_acc, neuron_frequencies, restricted_and_excluded)
from .model import train_mask


def summarise_run(res):
    curve = res["curve"]
    memorised = next((r["step"] for r in curve if r["train_acc"] >= 0.99), None)
    last = curve[-1]
    return {
        "train_99_at": memorised,
        "test_99_at": res["grokked_at"],
        "final_step": last["step"],
        "final_train_acc": last["train_acc"],
        "final_test_acc": last["test_acc"],
        "final_weight_norm": last["weight_norm"],
    }


def analyse_model(model, p, mask, rng):
    """The Fourier picture for one trained model."""
    logits, neurons = logits_and_neurons(model, p)
    fve, parts, mean = logit_components(logits, p)
    keys = key_frequencies(fve)
    restricted, excluded = restricted_and_excluded(logits, p, keys, parts, mean)
    spectrum = embedding_spectrum(model, p)
    best, share, alive = neuron_frequencies(neurons, p)
    in_keys = torch.tensor([b in keys for b in best.tolist()])
    others = [k for k in range(1, (p - 1) // 2 + 1) if k not in keys]
    random_removed = [ablate_embedding(model, p, remove=rng.sample(others, len(keys))) for _ in range(10)]
    test = ~mask
    return {
        "key_frequencies": keys,
        "logit_variance_explained_by_keys": fve[[k - 1 for k in keys]].sum().item(),
        "logit_variance_explained_per_key": {k: fve[k - 1].item() for k in keys},
        "embedding_energy_in_keys": spectrum[[k - 1 for k in keys]].sum().item(),
        "neurons_alive": int(alive.sum()),
        "neurons_mostly_one_key_frequency": int((alive & in_keys & (share >= 0.8)).sum()),
        "neuron_share_explained_by_best_frequency_median": share[alive].median().item(),
        "test_acc": loss_and_acc(logits, p, test)[1],
        "restricted_logits": dict(zip(("test_loss", "test_acc"), loss_and_acc(restricted, p, test))),
        "excluded_logits": dict(zip(("test_loss", "test_acc"), loss_and_acc(excluded, p, test))),
        "embedding_keep_only_keys_acc": ablate_embedding(model, p, keep=keys),
        "embedding_remove_keys_acc": ablate_embedding(model, p, remove=keys),
        "embedding_remove_random_nonkeys_acc_mean": sum(random_removed) / len(random_removed),
        "embedding_remove_random_nonkeys_acc_min": min(random_removed),
    }


def progress(checkpoints, p, mask, keys):
    """Progress measures through training, with key frequencies taken from the
    final model (as in Nanda et al.)."""
    rows = []
    for step, model in checkpoints:
        logits, _ = logits_and_neurons(model, p)
        fve, parts, mean = logit_components(logits, p)
        restricted, excluded = restricted_and_excluded(logits, p, keys, parts, mean)
        train_loss, train_acc = loss_and_acc(logits, p, mask)
        test_loss, test_acc = loss_and_acc(logits, p, ~mask)
        rows.append({
            "step": step,
            "train_loss": train_loss, "test_loss": test_loss, "test_acc": test_acc,
            "restricted_train_loss": loss_and_acc(restricted, p, mask)[0],
            "excluded_train_loss": loss_and_acc(excluded, p, mask)[0],
            "key_logit_fve": fve[[k - 1 for k in keys]].sum().item(),
            "weight_norm": sum(w.pow(2).sum() for w in model.parameters()).sqrt().item(),
        })
    return rows


def events(progress_rows, curve):
    """When things happen during training, from the checkpoints (every 250
    steps) and the logged curve (every 100 steps)."""
    def first(rows, test):
        return next((r["step"] for r in rows if test(r)), None)
    peak = max(progress_rows, key=lambda r: r["weight_norm"])
    memorised = first(curve, lambda r: r["train_acc"] >= 0.99)
    return {
        "train_acc_99": memorised,
        "key_logit_fve_above_0.5": first(progress_rows, lambda r: r["key_logit_fve"] >= 0.5),
        "restricted_train_loss_below_0.1": first(progress_rows, lambda r: r["restricted_train_loss"] < 0.1),
        # After memorisation: does the training fit still work without the
        # key frequencies? (At initialisation every loss is above 1.)
        "excluded_train_loss_above_1": first(progress_rows, lambda r: r["step"] > memorised and r["excluded_train_loss"] > 1),
        "test_acc_50": first(curve, lambda r: r["test_acc"] >= 0.5),
        "test_acc_99": first(curve, lambda r: r["test_acc"] >= 0.99),
        "weight_norm_peak_step": peak["step"],
        "weight_norm_peak": peak["weight_norm"],
        "weight_norm_final": progress_rows[-1]["weight_norm"],
    }


def write_metrics(data, out, p, main, seeds):
    rng = random.Random(0)
    wd = torch.load(data / "wd.pt", weights_only=False)
    metrics = {"p": p, "main_setting": main, "weight_decay_sweep": {}, "fraction_sweep": {}, "main_runs": {}}
    for name, res in wd.items():
        metrics["weight_decay_sweep"][name] = summarise_run(res) | {"config": {k: res["config"][k] for k in ("seed", "fraction", "weight_decay")}}
    frac_file = data / "fraction.pt"
    if frac_file.exists():
        for name, res in torch.load(frac_file, weights_only=False).items():
            metrics["fraction_sweep"][name] = summarise_run(res) | {"config": {k: res["config"][k] for k in ("seed", "fraction", "weight_decay")}}
    for name, res in wd.items():
        if not res["checkpoints"]:
            continue
        seed = res["config"]["seed"]
        mask = train_mask(p, main["fraction"], seed)
        final_step, final = res["checkpoints"][-1]
        summary = analyse_model(final, p, mask, rng) | {"step": final_step}
        summary["progress"] = progress(res["checkpoints"], p, mask, summary["key_frequencies"])
        summary["events"] = events(summary["progress"], res["curve"])
        metrics["main_runs"][name] = summary
        print(name, {k: v for k, v in summary.items() if k != "progress"}, flush=True)
    out.write_text(json.dumps(metrics, indent=1) + "\n")
