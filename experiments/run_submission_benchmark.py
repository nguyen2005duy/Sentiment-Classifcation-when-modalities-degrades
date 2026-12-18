"""Reproduce the sentiment paper benchmark using condition-matched cached features."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from train_evidential_noisy_multimodal_gpu import (
    EFTMCProposedNet, SoftmaxXModalNet, TMCEvidentialNet, compute_ece, edl_loss,
)


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
MANIFEST = ROOT / "unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv"
STEM = ROOT / "research/results/submission_benchmark"
MODELS = {"Softmax": SoftmaxXModalNet, "TMC": TMCEvidentialNet, "EF-TMC": EFTMCProposedNet}
VIEWS = {"clean": "fer_clean", "s1": "fer_s1", "s3": "fer_s3", "dark": "fer_dark"}
# Each value names the cached vision, audio and transcript input independently.
CONDITIONS = {
    "Reference clean": ("clean", "clean", "reference"),
    "Vision only degraded": ("s1", "clean", "reference"),
    "Audio only filtered": ("clean", "muffled", "reference"),
    "Filtered Whisper only": ("clean", "clean", "whisper"),
    "Filtered audio + Whisper": ("clean", "muffled", "whisper"),
    "Filtered audio + Whisper + S1": ("s1", "muffled", "whisper"),
    "Filtered audio + Whisper + S3": ("s3", "muffled", "whisper"),
    "Filtered audio + Whisper + dark cloth": ("dark", "muffled", "whisper"),
    "S1 + filtered audio + 5 dB Whisper only": ("s1", "muffled", "noisy_whisper"),
    "S1 + filtered audio, text absent": ("s1", "muffled", None),
    "S1 face only": ("s1", None, None),
    "Filtered audio + Whisper, face absent": (None, "muffled", "whisper"),
}


def source_group(row):
    if row["source_dataset"] == "CMU-MOSEI":
        return "MOSEI/" + row["original_sample_id"].split("$_$")[0]
    if row["source_dataset"] == "MELD":
        return "MELD/" + row["split"] + "/" + row["original_sample_id"].split("_utt")[0]
    raise ValueError(f"Unexpected dataset {row['source_dataset']}")


def cache_rows(cache, ids):
    index = {sample_id: i for i, sample_id in enumerate(cache["sample_id"])}
    if len(index) != len(cache["sample_id"]):
        raise ValueError("Duplicate sample IDs in feature cache")
    return np.array([index[s] for s in ids])


def matrix(cache, fields, index):
    return np.concatenate([cache[field][index] for field in fields], axis=1).astype(np.float32)


def projection(fit, inputs, components, fitted=None):
    fit = np.nan_to_num(fit, nan=0, posinf=0, neginf=0)
    scaler = StandardScaler().fit(fit)
    pca = PCA(n_components=components, random_state=42, svd_solver="randomized")
    pca.fit(scaler.transform(fit))
    if fitted is not None:
        fitted.extend([scaler,pca])
    return {key: pca.transform(scaler.transform(np.nan_to_num(value, nan=0, posinf=0, neginf=0)))
            .astype(np.float32) for key, value in inputs.items()}


def load_data(extra_test_vision=None, text_transform=None, audio_transform=None, vision_transform=None):
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        manifest = {row["sample_id"]: row for row in csv.DictReader(handle)}
    with np.load(EXP / "features_roberta_sent.npz", allow_pickle=True) as small:
        ids = small["sample_id"]
        split = small["split"]
        datasets = small["source_dataset"]
        labels = small["sent_bin"]
        emotion = small["emo7"]
        small_text = matrix(small, ["roberta_emb", "roberta_logits"], np.arange(len(ids)))
    tr = np.flatnonzero((split == "train") & (datasets == "CMU-MOSEI"))
    va = np.flatnonzero((split == "validation") & (datasets == "CMU-MOSEI"))
    te = np.flatnonzero(split == "test")
    expected = {"train", "validation", "test"}
    if set(split) != expected or len(np.unique(ids)) != len(ids) or set(labels) != {0, 1}:
        raise ValueError("Unexpected sentiment split, IDs or labels")
    if np.any((emotion < 0) | (emotion > 6)):
        raise ValueError("Unexpected auxiliary emotion label")
    for s, sp, ds in zip(ids, split, datasets, strict=True):
        if manifest[s]["split"] != sp or manifest[s]["source_dataset"] != ds:
            raise ValueError(f"Manifest and cache disagree for {s}")
    groups = np.array([source_group(manifest[s]) for s in ids])
    if any(set(groups[a]) & set(groups[b]) for a, b in ((tr, va), (tr, te), (va, te))):
        raise ValueError("A source group crosses evaluation splits")
    base, cal = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
                     .split(tr, labels[tr], groups[tr]))
    fit, cal = tr[base], tr[cal]

    with np.load(EXP / "features_roberta_large_sent.npz", allow_pickle=True) as large:
        large_text = matrix(large, ["roberta_large_emb", "roberta_large_logits"], cache_rows(large, ids))
    mini, vision = [], {view: [] for view in VIEWS}
    for s in ids:
        with np.load(EXP / "features_sent_deep" / f"{s}.npz") as data:
            mini.append(data["text_emb"])
        with np.load(EXP / "features_micro_fer" / f"{s}.npz") as data:
            for view, key in VIEWS.items():
                vision[view].append(data[key])
    vision = {key: np.stack(value) for key, value in vision.items()}
    reference = np.concatenate((large_text, small_text, np.stack(mini)), axis=1)
    with np.load(EXP / "features_whisper_masked_asr_trainval.npz", allow_pickle=True) as train_asr:
        training_whisper = train_asr["t_asr_muf_raw"][cache_rows(train_asr, ids[np.r_[tr, va]])]
    with np.load(EXP / "features_whisper_masked_asr_test.npz", allow_pickle=True) as test_asr:
        order = cache_rows(test_asr, ids[te])
        whisper = np.empty_like(reference)
        whisper[np.r_[tr, va]] = training_whisper
        whisper[te] = test_asr["t_muf_raw"][order]
        # MELD development clips are excluded from every model and calibration step.
        whisper[(split == "validation") & (datasets == "MELD")] = 0
        noisy_whisper = np.zeros_like(reference)
        noisy_whisper[te] = test_asr["t_noisy_raw"][order]
        wer = {"filtered": float(test_asr["wer_muf"]), "filtered_plus_5dB": float(test_asr["wer_noisy"])}
    texts = projection(np.vstack((reference[fit], whisper[fit])),
                       {"reference": reference, "whisper": whisper, "noisy_whisper": noisy_whisper}, 256, text_transform)
    with np.load(EXP / "features_hubert_er.npz", allow_pickle=True) as hub:
        order = cache_rows(hub, ids)
        raw_audio = {v: matrix(hub, [f"hubert_{v}", f"hubert_{v}_logits"], order)
                     for v in ("clean", "muffled")}
    audio = projection(raw_audio["clean"][fit], raw_audio, 192, audio_transform)
    if extra_test_vision is not None:
        candidate_ids, candidate_views = extra_test_vision
        index = {sample_id: pos for pos, sample_id in enumerate(ids)}
        matches = np.array([index[s] for s in candidate_ids])
        if len(np.unique(matches)) != len(matches) or not np.all(split[matches] == "test"):
            raise ValueError("Additional visual views require unique official test IDs")
        if set(vision) & set(candidate_views):
            raise ValueError("Additional visual views must use new condition names")
        vision.update(candidate_views)
    vision = projection(vision["clean"][fit], vision, 128, vision_transform)
    if extra_test_vision is not None:
        for name in candidate_views:
            expanded = np.zeros_like(vision["clean"])
            expanded[matches] = vision[name]
            vision[name] = expanded
    print(f"{len(fit)} training, {len(cal)} calibration, {len(va)} model selection, {len(te)} test", flush=True)
    return ids, datasets, labels, emotion, groups, fit, cal, va, te, texts, audio, vision, wer


class Inputs:
    def __init__(self, texts, audio, vision, device):
        self.text, self.audio, self.vision = [
            {key: torch.from_numpy(value).to(device) for key, value in block.items()}
            for block in (texts, audio, vision)
        ]
        self.device = device

    def batch(self, index, view, audio, transcript):
        selectors = ((self.text, transcript), (self.audio, audio), (self.vision, view))
        active = []
        for block, mode in selectors:
            if mode is None:
                first = next(iter(block.values()))
                active.append(first.new_zeros((len(index), first.shape[1])))
            else:
                active.append(block[mode][index])
        # The archived architectures take three additional inputs. Constant
        # zeros prevent clean-frame metadata or an unmasked crop entering evaluation.
        inactive = active[0].new_zeros((len(index), 1))
        return (*active, inactive, inactive, inactive)


def infer(model, inputs, index, condition, batch=256):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(*inputs.batch(index[i:i + batch], *condition))["probs"].cpu().numpy()
                               for i in range(0, len(index), batch)])


def train_model(name, seed, inputs, fit, val, labels, emotion, args):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = inputs.device
    y = torch.as_tensor(labels, device=device)
    emo = torch.as_tensor(emotion, device=device)
    dims = (256, 192, 128, 1, 1, 1)
    cls = MODELS[name]
    options = {}
    if name == "EF-TMC":
        options["ref_norms"] = tuple(float(torch.quantile(block[view][fit].norm(dim=1), .95))
                                     for block, view in ((inputs.text, "reference"), (inputs.audio, "clean"),
                                                         (inputs.vision, "clean")))
    model = cls(*dims, h=args.width, **options).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2.5e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    counts = np.bincount(labels[fit], minlength=2)
    weight = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), device=device, dtype=torch.float32)
    chooser = getattr(args, "view_schedule", None)
    best, best_state = -np.inf, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        if chooser is not None:
            chooser.begin(epoch)
        order = rng.permutation(fit)
        for start in range(0, len(order), args.batch_size):
            ix = order[start:start + args.batch_size]
            keep = torch.as_tensor(rng.random((3, len(ix), 1)) >= np.array([.25, .15, .15])[:, None, None],
                                   device=device)
            if getattr(args, "disable_modality_dropout", False):
                keep.fill_(True)
            policy = getattr(args, "text_policy", None)
            if hasattr(policy, "bind_keep"):
                policy.bind_keep(keep)
            compared = []
            for condition in (("clean", "clean", "reference"), ("s1", "muffled", "whisper")):
                if chooser is not None and compared:
                    t, a, v, u, mot, meta = chooser.batch(inputs, ix, keep)
                else:
                    t, a, v, u, mot, meta = inputs.batch(ix, *condition)
                if getattr(args, "text_policy", None) is not None:
                    text_input = args.text_policy(t, keep[0], ix, len(compared))
                elif getattr(args, "swap_dropped_text", False):
                    # Batch order is randomized each epoch and both paired views share the donor.
                    text_input = torch.where(keep[0], t, t.roll(1, dims=0))
                else:
                    text_input = t * keep[0]
                compared.append(model(text_input, a * keep[1], v * keep[2], u, mot, meta))
            if chooser is not None:
                chooser.observe(ix, compared, y[ix])
            losses = []
            for out in compared:
                if name == "Softmax":
                    loss = F.cross_entropy(out["logits"], y[ix], weight=weight)
                else:
                    ramp = min(1.0, 2 * epoch / args.epochs)
                    loss = edl_loss(out["alpha_comb"], y[ix], ramp, cls_weights=weight)
                    loss += 0.2 * torch.stack([edl_loss(alpha, y[ix], ramp, cls_weights=weight)
                                              for alpha in out["alphas"]]).mean()
                    if name == "EF-TMC":
                        loss += 0.3 * edl_loss(out["alpha_fused"], y[ix], ramp, cls_weights=weight)
                if "emo" in out:
                    loss += 0.15 * F.cross_entropy(out["emo"], emo[ix])
                losses.append(loss)
            loss = torch.stack(losses).mean()
            loss += 0.35 * (1 - F.cosine_similarity(compared[1]["zf"], compared[0]["zf"].detach()).mean())
            margin_loss = getattr(args, "margin_loss", None)
            if margin_loss is not None:
                loss = loss + margin_loss(compared[0]["probs"], compared[1]["probs"], y[ix])
            penalty = getattr(args, "shift_penalty", None)
            if penalty is not None:
                delta = compared[1]["probs"][:, 1] - compared[0]["probs"][:, 1].detach()
                if penalty == "class":
                    loss = loss + torch.stack([delta[y[ix] == c].mean().square()
                                               for c in (0, 1) if (y[ix] == c).any()]).mean()
                elif penalty == "global":
                    loss = loss + delta.mean().square()
                else:
                    raise ValueError(penalty)
            auxiliary = getattr(args, "auxiliary", None)
            if auxiliary is not None:
                loss = loss + auxiliary(model, inputs, ix, y[ix], epoch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
        schedule.step()
        if getattr(args, "fixed_final_epoch", False):
            # No development condition is consulted in the fixed-length protocol.
            if epoch == args.epochs:
                print(f"seed {seed} {name} fixed epoch {epoch}", flush=True)
                return model
            continue
        val_conditions = (CONDITIONS["Reference clean"], CONDITIONS["Filtered audio + Whisper + S1"])
        score = np.mean([balanced_accuracy_score(labels[val], infer(model, inputs, val, condition).argmax(1))
                         for condition in val_conditions])
        if chooser is not None:
            chooser.validation.append(score)
        if score > best:
            best = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"seed {seed} {name} selected on MOSEI validation UAR {best:.4f}", flush=True)
    return model


def scale_temperature(probabilities, temperature):
    p = np.clip(probabilities[:, 1], 1e-6, 1 - 1e-6)
    scaled = expit((np.log(p) - np.log1p(-p)) / temperature)
    return np.column_stack((1 - scaled, scaled))


def scores(y, p):
    cls = p.argmax(1)
    return dict(acc2=accuracy_score(y, cls), uar=balanced_accuracy_score(y, cls),
                macro_f1=f1_score(y, cls, average="macro"), ece=compute_ece(p, y),
                nll=log_loss(y, p), brier=np.mean((p[:, 1] - y) ** 2))


def paired_uar_interval(labels, groups, a, b, seed=42):
    _, clusters = np.unique(groups, return_inverse=True)
    n = clusters.max() + 1
    differences = (a.argmax(-1) == labels).astype(float) - (b.argmax(-1) == labels)
    deltas = differences.mean(0)
    rng = np.random.default_rng(seed)
    sample = rng.integers(n, size=(2000, n))
    boot, point = np.zeros(len(sample)), 0.
    for label in (0, 1):
        keep = labels == label
        count = np.bincount(clusters[keep], minlength=n)
        contribution = np.bincount(clusters[keep], weights=deltas[keep], minlength=n)
        denom = count[sample].sum(1)
        boot += .5 * np.divide(contribution[sample].sum(1), denom,
                               out=np.full(len(sample), np.nan), where=denom != 0)
        point += .5 * deltas[keep].mean()
    return [point, *np.nanpercentile(boot, [2.5, 97.5])]


def write_results(stem, args, ids, datasets, labels, groups, fit, cal, val, test, wer, probs, temps, started):
    stem.parent.mkdir(parents=True, exist_ok=True)
    split = {name: dict(Counter(datasets[ix])) for name, ix in
             (("fit", fit), ("calibration", cal), ("validation", val), ("test", test))}
    np.savez_compressed(stem.with_suffix(".npz"), sample_id=ids[test], dataset=datasets[test],
                        source_group=groups[test], label=labels[test], fit_ids=ids[fit],
                        calibration_ids=ids[cal], validation_ids=ids[val], seeds=args.seeds,
                        model=np.array(list(probs)), condition=np.array(list(CONDITIONS)),
                        probabilities=np.stack([np.stack([p[c] for c in CONDITIONS], axis=1) for p in probs.values()], axis=1))
    results, deltas = {}, {}
    lines = ["# Corrected masked-sentiment benchmark", "",
             f"Seeds {args.seeds}. Width {args.width}. Epochs {args.epochs}. Batch {args.batch_size}.", "",
             "CMU-MOSEI supplies the fit, group-held-out calibration and validation splits. MELD is external transfer.",
             "All face masks and filtering are simulated. S3 and dark-cloth face views are held out from fitting.",
             "Vision uses the full-face cache for the specified view. The audio branch uses HuBERT from the named condition.",
             "Whisper runs on filtered speech. The 5 dB condition changes the Whisper input only in this cached benchmark.",
             "There is no Whisper-on-original-audio control in this cache. Reference versus Whisper comparisons include ordinary ASR errors.",
             "The HuBERT and Whisper caches use the same filtering recipe with maximum lengths of 10 and 12 seconds, respectively.",
             "Temperature is fit using only source groups held out from the official training split.", "",
             f"Split counts `{split}`.", f"Cached Whisper WER `{wer}`.", ""]
    for dataset in ("Pooled", *sorted(set(datasets[test]))):
        ix = np.ones(len(test), dtype=bool) if dataset == "Pooled" else datasets[test] == dataset
        y = labels[test][ix]
        results[dataset], deltas[dataset] = {}, {}
        lines += [f"## {dataset} ({ix.sum()} test clips)", "",
                  "| Condition | Model | Acc-2 | UAR ± seed SD | Macro-F1 | ECE | NLL | Brier |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for name in probs:
            results[dataset][name], deltas[dataset][name] = {}, {}
            for cond in CONDITIONS:
                p = np.asarray(probs[name][cond])[:, ix]
                entries = [scores(y, pp) for pp in p]
                aggregate = {m: {"mean": float(np.mean([entry[m] for entry in entries])),
                                 "seed_sd": float(np.std([entry[m] for entry in entries], ddof=1))}
                             for m in entries[0]}
                results[dataset][name][cond] = aggregate
                m = {key: val["mean"] for key, val in aggregate.items()}
                lines.append(f"| {cond} | {name} | {m['acc2']:.3f} | {m['uar']:.3f} ± {aggregate['uar']['seed_sd']:.3f} "
                             f"| {m['macro_f1']:.3f} | {m['ece']:.3f} | {m['nll']:.3f} | {m['brier']:.3f} |")
                if cond != "Reference clean":
                    deltas[dataset][name][cond] = paired_uar_interval(
                        y, groups[test][ix], p, np.asarray(probs[name]["Reference clean"])[:, ix])
        lines.append("")
        primary = "Filtered audio + Whisper + S1"
        lines += ["| Model | S1 filtered-ASR UAR minus reference in points (95% CI) |",
                  "|---|---:|"]
        for name in probs:
            d, lo, hi = 100 * np.array(deltas[dataset][name][primary])
            lines.append(f"| {name} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        lines.append("")
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(
        dict(seeds=args.seeds, model_width=args.width, epochs=args.epochs, batch_size=args.batch_size,
             elapsed_seconds=round(time.monotonic() - started, 1), split_counts=split,
             whisper_wer=wer, temperatures=temps, conditions=CONDITIONS, metrics=results,
             paired_uar_minus_reference=deltas), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {stem} (Markdown, JSON and per-clip probabilities)", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=STEM)
    args = parser.parse_args(argv)
    if len(set(args.seeds)) < 3 or len(set(args.seeds)) != len(args.seeds):
        parser.error("provide at least three distinct seeds")
    if min(args.epochs, args.batch_size, args.cpu_threads, args.width) < 1 or args.width % 4:
        parser.error("epochs, batch size and threads must be positive, and width divisible by four")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.set_num_threads(args.cpu_threads)
    start = time.monotonic()
    ids, ds, y, emo, groups, fit, cal, val, test, t, a, v, wer = load_data()
    inputs = Inputs(t, a, v, device)
    all_names = (*MODELS, "Temperature-scaled softmax", "Evidential hybrid")
    probs = {m: {c: [] for c in CONDITIONS} for m in all_names}
    temps = []
    for seed in args.seeds:
        for name in MODELS:
            model = train_model(name, seed, inputs, fit, val, y, emo, args)
            if name == "Softmax":
                p_cal = np.concatenate([infer(model, inputs, cal, CONDITIONS[c]) for c in
                                        ("Reference clean", "Filtered audio + Whisper + S1")])
                result = minimize_scalar(lambda value: log_loss(np.tile(y[cal], 2),
                                                                  scale_temperature(p_cal, value)),
                                         bounds=(.15, 8), method="bounded")
                if not result.success:
                    raise RuntimeError("Failed to fit temperature")
                temps.append(float(result.x))
            for cond, mode in CONDITIONS.items():
                p = infer(model, inputs, test, mode)
                probs[name][cond].append(p)
                if name == "Softmax":
                    probs["Temperature-scaled softmax"][cond].append(scale_temperature(p, temps[-1]))
        for cond in CONDITIONS:
            probs["Evidential hybrid"][cond].append(.25 * probs["Softmax"][cond][-1] +
                                                    .40 * probs["TMC"][cond][-1] + .35 * probs["EF-TMC"][cond][-1])
    write_results(args.output, args, ids, ds, y, groups, fit, cal, val, test, wer, probs, temps, start)


if __name__ == "__main__":
    main()
