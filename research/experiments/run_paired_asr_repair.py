"""Evaluate matched Whisper transcript repairs with simple sentiment classifiers."""

import argparse
import csv
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, normalize

from audit_asr_negation import CACHE, MANIFEST, NEGATION, PROJECT, words


# Keep the rule fixed before scoring. The categories select candidates for a
# lexical diagnostic and do not infer the contextual meaning of each edit.
POLARITY = NEGATION | set("""
    awful amazing awesome bad beautiful best better boring disappointing
    disappointed enjoy enjoyed excellent fantastic favorite fun funny good
    great happy hate hated horrible like liked love loved lovely negative
    nice perfect poor positive sad sucks terrible ugly unhappy unpleasant
    want wanted wonderful worse worst
""".split())
FUNCTION = set("""
    a an the of to in at by for from on with as it its he him his she her
    they them their we us our you your i me my is are was were be been
    this that these those and or
""".split())
SEEDS = (42, 43, 44)
MODELS = ("Text", "Text + audio", "Text + audio + clean video", "Text + audio + masked video")
VARIANTS = ("Whisper", "Cue repair", "Control repair")


def source_group(row):
    if row["source_dataset"] == "CMU-MOSEI":
        return ("MOSEI", row["original_sample_id"].split("$_$")[0])
    return ("MELD", row["split"], row["original_sample_id"].split("_utt")[0])


def is_cue(word):
    return word in POLARITY or word.endswith("n't")


def repaired_variants(reference, hypothesis):
    cue_edits, control_edits = [], []
    for edit in Levenshtein.editops(reference, hypothesis):
        original = reference[edit.src_pos:edit.src_pos + 1] if edit.tag != "insert" else []
        recognized = hypothesis[edit.dest_pos:edit.dest_pos + 1] if edit.tag != "delete" else []
        terms = original + recognized
        if any(map(is_cue, terms)):
            cue_edits.append((edit, original))
        elif all(word in FUNCTION for word in terms):
            # Skip controls next to a cue because they may change its meaning.
            neighbors = reference[max(0, edit.src_pos - 1):edit.src_pos + 2]
            neighbors += hypothesis[max(0, edit.dest_pos - 1):edit.dest_pos + 2]
            if not any(map(is_cue, neighbors)):
                control_edits.append((edit, original))
    controls = {edit.tag: (edit, original) for edit, original in reversed(control_edits)}
    for edit, original in cue_edits:
        if edit.tag not in controls:
            continue
        outputs = [hypothesis]
        for repair, word in ((edit, original), controls[edit.tag]):
            end = repair.dest_pos + (repair.tag != "delete")
            outputs.append(hypothesis[:repair.dest_pos] + word + hypothesis[end:])
        return tuple(" ".join(tokens) for tokens in outputs), edit.tag
    return None


def numeric_views(clean, views, fitting, seed):
    scaler = StandardScaler().fit(clean[fitting])
    basis = PCA(n_components=64, svd_solver="randomized", random_state=seed)
    basis.fit(scaler.transform(clean[fitting]))
    return [csr_matrix(normalize(basis.transform(scaler.transform(view)))) for view in views]


def fit_classifier(train, labels):
    return LogisticRegression(C=4, class_weight="balanced", max_iter=500).fit(train, labels)


def metrics(y, p):
    predicted = p >= 0.5
    confident = np.maximum(p, 1 - p)
    correct = predicted == y
    bins = np.minimum((confident * 10).astype(int), 9)
    ece = sum(abs(np.sum((correct - confident)[bins == i])) for i in range(10)) / len(y)
    return np.array([correct.mean(), balanced_accuracy_score(y, predicted),
                     f1_score(y, predicted, average="macro"), ece])


def cluster_ci(values, groups, rng):
    unique = sorted(set(groups))
    index = {group: i for i, group in enumerate(unique)}
    labels = [index[group] for group in groups]
    size = np.bincount(labels)
    total = np.bincount(labels, weights=values)
    resampled = rng.integers(0, len(unique), size=(2000, len(unique)))
    stats = total[resampled].sum(1) / size[resampled].sum(1)
    return values.mean(), *np.percentile(stats, [2.5, 97.5])


def result_report(output, y, predicted, datasets, groups, edits, n_train, all_test):
    full_y, full_pred, full_groups, matched = all_test
    rng = np.random.default_rng(42)
    y3 = y[None, None, None, :]
    correct = (predicted >= 0.5) == y3
    true_p = np.where(y3, predicted, 1 - predicted)
    losses = -np.log(np.clip(true_p, 1e-7, 1))
    lines = [
        "# Paired ASR repair and multimodal sentiment",
        "",
        f"Eligible matches among {len(full_y):,} cached Whisper test clips. Classifiers trained on "
        f"{n_train:,} official CMU-MOSEI training clips using 90% of source-video groups per seed.",
        f"Seeds {', '.join(map(str, SEEDS))}. MELD is transfer evaluation.",
        "",
        f"Matched {len(y)} utterances ({dict(sorted((str(d), int(np.sum(datasets == d))) for d in set(datasets)))}) "
        f"with repairs of type {dict(sorted((e, edits.count(e)) for e in set(edits)))}.",
        "Each selected clip has one sentiment-cue repair and one ordinary function-word "
        "repair of the same edit type. Selection uses only reference and Whisper text.",
        "The lexical categories are heuristics and the repairs are diagnostic oracle interventions.",
        "",
        "The ASR and audio features both come from the low-pass-filtered condition. Video uses "
        "the cached clean or surgical-mask FER features. The same video-enabled classifier scores both views.",
        "No reference-transcript metadata enters the models. Negative log-likelihood uses raw probabilities.",
        "",
    ]
    for dataset in ("Pooled", *sorted(set(datasets))):
        keep = np.ones(len(y), dtype=bool) if dataset == "Pooled" else datasets == dataset
        subset_groups = [g for g, use in zip(groups, keep, strict=True) if use]
        lines.extend([
            f"## {dataset}", "",
            f"{keep.sum()} matched utterances across {len(set(subset_groups))} source videos or dialogues.",
            "",
            "| Model | Whisper Acc-2 / UAR / macro-F1 / ECE | Cue repair accuracy | Control repair accuracy | Cue vs. control accuracy gap in points (95% CI) | Cue vs. control NLL improvement (95% CI) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for m, name in enumerate(MODELS):
            raw = np.stack([metrics(y[keep], p[keep]) for p in predicted[:, m, 0]])
            mean = raw.mean(0)
            std = raw.std(0, ddof=1)
            main_metrics = " / ".join(f"{a:.3f} ± {b:.3f}" for a, b in zip(mean, std, strict=True))
            acc = correct[:, m].mean(0)[:, keep]
            gap, lo, hi = cluster_ci(100 * (acc[1] - acc[2]), subset_groups, rng)
            nll = (losses[:, m, 2] - losses[:, m, 1]).mean(0)[keep]
            d, dl, dh = cluster_ci(nll, subset_groups, rng)
            lines.append(f"| {name} | {main_metrics} | {acc[1].mean():.3f} | {acc[2].mean():.3f} "
                         f"| {gap:+.2f} [{lo:+.2f}, {hi:+.2f}] | {d:+.3f} [{dl:+.3f}, {dh:+.3f}] |")
        lines.extend([
            "",
            "| Comparison on original Whisper | Wrong→right % | Right→wrong % | Net accuracy points (95% CI) |",
            "|---|---:|---:|---:|",
        ])
        transitions = ((1, 0), (2, 1), (3, 1), (3, 0), (3, 2))
        for after, before in transitions:
            first, second = correct[:, before, 0][:, keep], correct[:, after, 0][:, keep]
            rescue = (~first & second).mean(0) * 100
            harm = (first & ~second).mean(0) * 100
            d, lo, hi = cluster_ci(rescue - harm, subset_groups, rng)
            lines.append(f"| {MODELS[after]} vs. {MODELS[before]} | {rescue.mean():.2f} "
                         f"| {harm.mean():.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        lines.append("")
    lines.extend([
        "## Full-test comparison",
        "",
        "This follow-up comparison was added after the matched pilot. The same seeded models "
        "score the original Whisper output for every test clip.",
        "",
        "| Cohort | N | Clean video UAR | Masked video UAR | Masked minus clean accuracy points (95% CI) |",
        "|---|---:|---:|---:|---:|",
    ])
    full_correct = (full_pred >= 0.5) == full_y[None, None, :]
    paired_delta = 100 * (full_correct[:, 3].astype(float) - full_correct[:, 2]).mean(0)
    for name, keep in (("Full test", np.ones(len(full_y), dtype=bool)),
                       ("Matched", matched), ("Remaining test clips", ~matched)):
        clean_uar, masked_uar = [np.mean([balanced_accuracy_score(full_y[keep], p[keep] >= 0.5)
                                         for p in full_pred[:, m]]) for m in (2, 3)]
        selected_groups = [group for group, include in zip(full_groups, keep, strict=True) if include]
        d, lo, hi = cluster_ci(paired_delta[keep], selected_groups, rng)
        lines.append(f"| {name} | {keep.sum()} | {clean_uar:.3f} | {masked_uar:.3f} | "
                     f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    unique = sorted(set(full_groups))
    group_index = {group: i for i, group in enumerate(unique)}
    in_group = np.array([group_index[group] for group in full_groups])
    resampled = rng.integers(0, len(unique), size=(2000, len(unique)))
    boot_deltas = []
    for keep in (matched, ~matched):
        counts = np.bincount(in_group[keep], minlength=len(unique))
        totals = np.bincount(in_group[keep], weights=paired_delta[keep], minlength=len(unique))
        boot_deltas.append(totals[resampled].sum(1) / counts[resampled].sum(1))
    contrast = paired_delta[matched].mean() - paired_delta[~matched].mean()
    lo, hi = np.percentile(boot_deltas[0] - boot_deltas[1], [2.5, 97.5])
    lines.extend(["", f"Difference in mask penalty, matched minus remaining: {contrast:+.2f} "
                      f"accuracy points (95% CI [{lo:+.2f}, {hi:+.2f}]).", ""])
    lines.extend([
        "Intervals resample source videos or dialogues within each table and average paired effects "
        "over seeds. Pooled intervals draw both datasets together. The selected subset describes "
        "clips with matched edits, and it is not a full-test benchmark.",
        "These comparisons are exploratory. They measure the effects of transcript repairs and "
        "input substitutions in the model, rather than the real-world effect of putting on a mask.",
    ])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "research/results/paired_asr_repair")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with MANIFEST.open(encoding="utf-8", newline="") as manifest:
        rows = {row["sample_id"]: row for row in csv.DictReader(manifest)}
    with np.load(PROJECT / "experiments/features_roberta_sent.npz", allow_pickle=True) as labels:
        train_ids = labels["sample_id"][labels["split"] == "train"].tolist()
        binary = dict(zip(labels["sample_id"], labels["sent_bin"], strict=True))
        test_ids = set(labels["sample_id"][labels["split"] == "test"])
    assert {rows[s]["source_dataset"] for s in train_ids} == {"CMU-MOSEI"}
    pairs, edits, eligible_ids = [], [], []
    with np.load(CACHE, allow_pickle=True) as cache:
        assert len(cache["sample_id"]) == len(test_ids)
        assert set(cache["sample_id"]) == test_ids
        ordered_test_ids = cache["sample_id"].tolist()
        whisper = [words(hypothesis) for hypothesis in cache["hyps_muf"]]
        for sample_id, hypothesis in zip(ordered_test_ids, whisper, strict=True):
            match = repaired_variants(words(rows[sample_id]["transcript"]), hypothesis)
            if match:
                variants, edit = match
                eligible_ids.append(sample_id)
                pairs.append(variants)
                edits.append(edit)
    print(f"Matched {len(eligible_ids)} of {len(test_ids)} test utterances", flush=True)
    train_groups = [source_group(rows[s]) for s in train_ids]
    groups = [source_group(rows[s]) for s in eligible_ids]
    assert set(train_groups).isdisjoint(groups)
    ds = np.array([rows[s]["source_dataset"] for s in eligible_ids])
    y = np.array([binary[s] for s in eligible_ids])
    assert all(len(set(y[ds == d])) == 2 for d in set(ds))

    ids = train_ids + ordered_test_ids
    n_train = len(train_ids)
    matched = np.isin(ordered_test_ids, eligible_ids)
    all_y = np.array([binary[s] for s in ordered_test_ids])
    train_text = [" ".join(words(rows[s]["transcript"])) for s in train_ids]
    train_y = np.array([binary[s] for s in train_ids])
    with np.load(PROJECT / "experiments/features_hubert_er.npz", allow_pickle=True) as hubert:
        index = {key: i for i, key in enumerate(hubert["sample_id"])}
        order = [index[s] for s in ids]
        audio = hubert["hubert_muffled"][order]
    video = {"fer_clean": [], "fer_s1": []}
    for sample_id in ids:
        with np.load(PROJECT / "experiments/features_micro_fer" / f"{sample_id}.npz") as vectors:
            for view in video:
                video[view].append(vectors[view])
    clean_video, masked_video = [np.stack(features) for features in video.values()]

    predictions = np.empty((len(SEEDS), len(MODELS), len(VARIANTS), len(y)))
    full_predictions = np.empty((len(SEEDS), len(MODELS), len(all_y)))
    distinct_groups = sorted(set(train_groups))
    for run, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        chosen = {distinct_groups[i] for i in rng.permutation(len(distinct_groups))[:round(0.9 * len(distinct_groups))]}
        fit = np.flatnonzero([group in chosen for group in train_groups])
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, token_pattern=r"(?u)\b[\w']+")
        vectorizer.fit([train_text[i] for i in fit])
        text_train = vectorizer.transform(train_text)
        text_asr = vectorizer.transform([" ".join(tokens) for tokens in whisper])
        text_repairs = [vectorizer.transform([pair[col] for pair in pairs]) for col in (1, 2)]
        [a] = numeric_views(audio, (audio,), fit, seed)
        vc, vm = numeric_views(clean_video, (clean_video, masked_video), fit, seed)
        ta_train = hstack((text_train[fit], a[fit]), format="csr")
        tav_train = vstack([hstack((ta_train, v[fit])) for v in (vc, vm)], format="csr")
        t = fit_classifier(text_train[fit], train_y[fit])
        ta = fit_classifier(ta_train, train_y[fit])
        tav = fit_classifier(tav_train, np.tile(train_y[fit], 2))
        def predict(inputs, audio_view, video_views):
            ta_inputs = hstack((inputs, audio_view), format="csr")
            results = [t.predict_proba(inputs)[:, 1], ta.predict_proba(ta_inputs)[:, 1]]
            for vision in video_views:
                x = hstack((ta_inputs, vision), format="csr")
                results.append(tav.predict_proba(x)[:, 1])
            return np.stack(results)

        video_test = (vc[n_train:], vm[n_train:])
        full_predictions[run] = predict(text_asr, a[n_train:], video_test)
        predictions[run, :, 0] = full_predictions[run][:, matched]
        for col, repaired in enumerate(text_repairs, start=1):
            predictions[run, :, col] = predict(repaired, a[n_train:][matched], [v[matched] for v in video_test])
        print(f"Finished seed {seed} ({len(fit)} train clips)", flush=True)

    with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("sample_id", "dataset", "source_group", "gold", "edit", "seed", "model", "transcript_variant", "p_positive"))
        for run, seed in enumerate(SEEDS):
            for model, name in enumerate(MODELS):
                for col, variant in enumerate(VARIANTS):
                    writer.writerows((s, d, "/".join(g), label, edit, seed, name, variant, prob)
                                     for s, d, g, label, edit, prob in
                                     zip(eligible_ids, ds, groups, y, edits, predictions[run, model, col], strict=True))
    all_test = (all_y, full_predictions, [source_group(rows[s]) for s in ordered_test_ids], matched)
    result_report(args.output.with_suffix(".md"), y, predictions, ds, groups, edits, n_train, all_test)
    print(f"Wrote {args.output.with_suffix('.md')} and per-clip predictions", flush=True)


if __name__ == "__main__":
    main()
