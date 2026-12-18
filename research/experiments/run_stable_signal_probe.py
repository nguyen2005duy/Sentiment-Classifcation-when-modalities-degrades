"""Probe which existing sentiment features carry signal through simulated masks."""

import argparse
import csv
from collections import defaultdict

import numpy as np
from scipy.sparse import hstack, vstack
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

from audit_asr_negation import CACHE, MANIFEST, PROJECT, words
from run_paired_asr_repair import SEEDS, cluster_ci, metrics, source_group


EXPERIMENTS = PROJECT / "experiments"
RESULT = PROJECT / "research/results/stable_signal_probe.md"
FACE_VIEWS = ("clean", "s1", "s3", "dark")
TOP_K = 64


def rank_features(clean, masked, y):
    paired_mean = (clean + masked) / 2
    separation = np.abs(paired_mean[y == 1].mean(0) - paired_mean[y == 0].mean(0))
    drift = np.sqrt(np.mean((clean - masked) ** 2, axis=0))
    return {
        "All full-face features": np.arange(clean.shape[1]),
        "Sentiment alone (64)": np.argsort(-separation, kind="stable")[:TOP_K],
        "Stability alone (64)": np.argsort(drift, kind="stable")[:TOP_K],
        "Sentiment and stability (64)": np.argsort(-separation / (0.25 + drift), kind="stable")[:TOP_K],
    }


def probe(y, train, tests):
    model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500)
    model.fit(train, np.tile(y, len(train) // len(y)))
    return [model.predict_proba(x)[:, 1] for x in tests]


def write_fusion_report(predictions, datasets, y, groups):
    lines = ["# Stability-selected face features with Whisper and audio", "",
             "Three seeds. Text is TF-IDF trained on CMU-MOSEI reference transcripts and evaluated on the "
             "cached Whisper output. Audio uses muffled HuBERT with 64 PCA components. The same 64-feature "
             "face selection rules are applied to a common text+audio baseline.",
             "Each fusion model trains on paired clean and surgical-mask face views. N95 and dark cloth "
             "are held out of fitting. MELD is transfer evaluation.", ""]
    rng = np.random.default_rng(42)
    for dataset in ("Pooled", "CMU-MOSEI", "MELD"):
        keep = np.ones(len(y), dtype=bool) if dataset == "Pooled" else datasets == dataset
        labels = y[keep]
        lines.extend([f"## {dataset} ({len(labels):,} clips)", "",
                      "| Model | Face view | Acc-2 | UAR (seed SD) | Macro-F1 | ECE |",
                      "|---|---|---:|---:|---:|---:|"])
        for (name, view), values in predictions.items():
            per_seed = np.stack([metrics(labels, p[keep]) for p in values])
            acc, uar, f1, ece = per_seed.mean(0)
            lines.append(f"| {name} | {view} | {acc:.3f} | {uar:.3f} ({per_seed[:, 1].std(ddof=1):.3f}) "
                         f"| {f1:.3f} | {ece:.3f} |")
        lines.extend(["", "| Test view and comparator | UAR difference in points | Accuracy difference in points (95% CI) |",
                      "|---|---:|---:|"])
        subset_groups = [g for g, use in zip(groups, keep, strict=True) if use]
        for view in ("s3", "dark"):
            a = np.array(predictions["Sentiment and stability (64)", view])[:, keep]
            for baseline, ref in (("Sentiment alone (64)", view), ("Text + audio", "none")):
                b = np.array(predictions[baseline, ref])[:, keep]
                uar_delta = 100 * np.mean([metrics(labels, p)[1] - metrics(labels, q)[1]
                                          for p, q in zip(a, b, strict=True)])
                paired = 100 * (((a >= 0.5) == labels).astype(float) - ((b >= 0.5) == labels)).mean(0)
                d, lo, hi = cluster_ci(paired, subset_groups, rng)
                lines.append(f"| {view} vs. {baseline} | {uar_delta:+.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        lines.append("")
    path = RESULT.with_name("stable_signal_fusion.md")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}", flush=True)


def run_fusion(rows, ids, datasets, y, train, test, groups, train_groups, face, audio):
    with np.load(CACHE, allow_pickle=True) as cache:
        whisper = dict(zip(cache["sample_id"], cache["hyps_muf"], strict=True))
    original = [" ".join(words(rows[s]["transcript"])) for s in ids]
    hypotheses = [" ".join(words(whisper[ids[i]])) for i in test]
    predictions = defaultdict(list)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        selected = {train_groups[j] for j in rng.permutation(len(train_groups))[:round(0.9 * len(train_groups))]}
        fit = np.array([i for i in train if groups[i] in selected])
        text = TfidfVectorizer(ngram_range=(1, 2), min_df=3, token_pattern=r"(?u)\b[\w']+")
        text_train = text.fit_transform([original[i] for i in fit])
        text_test = text.transform(hypotheses)
        scaler = StandardScaler().fit(audio[fit])
        standardized = scaler.transform(audio)
        pca = PCA(n_components=64, svd_solver="randomized", random_state=seed).fit(standardized[fit])
        ta_train = hstack((text_train, normalize(pca.transform(standardized[fit]))), format="csr")
        ta_test = hstack((text_test, normalize(pca.transform(standardized[test]))), format="csr")
        model = LogisticRegression(C=4, class_weight="balanced", max_iter=500).fit(ta_train, y[fit])
        predictions["Text + audio", "none"].append(model.predict_proba(ta_test)[:, 1])
        face_scale = StandardScaler().fit(face["clean"][fit])
        views = {view: face_scale.transform(face[view]) for view in FACE_VIEWS}
        ranking = rank_features(views["clean"][fit], views["s1"][fit], y[fit])
        for name in ("Sentiment alone (64)", "Sentiment and stability (64)"):
            columns = ranking[name]
            training = vstack([hstack((ta_train, normalize(views[v][fit][:, columns])))
                               for v in ("clean", "s1")], format="csr")
            tests = [hstack((ta_test, normalize(views[v][test][:, columns])), format="csr") for v in FACE_VIEWS]
            model = LogisticRegression(C=4, class_weight="balanced", max_iter=500).fit(training, np.tile(y[fit], 2))
            for view, matrix in zip(FACE_VIEWS, tests, strict=True):
                predictions[name, view].append(model.predict_proba(matrix)[:, 1])
        print(f"Finished fusion seed {seed} using {len(fit)} train clips", flush=True)
    write_fusion_report(predictions, datasets[test], y[test], [groups[i] for i in test])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", action="store_true", help="Test the two 64-feature rules with ASR and audio")
    args = parser.parse_args()
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = {row["sample_id"]: row for row in csv.DictReader(handle)}
    with np.load(EXPERIMENTS / "features_roberta_sent.npz", allow_pickle=True) as cache:
        selected = np.isin(cache["split"], ["train", "test"])
        ids = cache["sample_id"][selected]
        is_training = cache["split"][selected] == "train"
        y = cache["sent_bin"][selected]
        datasets = cache["source_dataset"][selected]
    train = np.flatnonzero(is_training)
    test = np.flatnonzero(~is_training)
    groups = [source_group(rows[s]) for s in ids]
    train_groups = sorted({groups[i] for i in train})
    assert set(train_groups).isdisjoint({groups[i] for i in test})
    assert set(datasets[train]) == {"CMU-MOSEI"}

    face = defaultdict(list)
    for sample_id in ids:
        with np.load(EXPERIMENTS / "features_micro_fer" / f"{sample_id}.npz") as cache:
            for view in FACE_VIEWS:
                face[view].append(cache[f"fer_{view}"])
            if not args.fusion:
                face["upper_micro"].append(cache["fer_upper_micro"])
                face["flow"].append(cache["upper_motion"])
    face = {view: np.stack(features) for view, features in face.items()}
    with np.load(EXPERIMENTS / "features_hubert_er.npz", allow_pickle=True) as cache:
        index = {s: i for i, s in enumerate(cache["sample_id"])}
        order = [index[s] for s in ids]
        audio = [cache[f"hubert_{v}"][order] for v in ("clean", "muffled")]

    if args.fusion:
        run_fusion(rows, ids, datasets, y, train, test, groups, train_groups, face, audio[1])
        return

    predictions = defaultdict(list)
    drifts = defaultdict(list)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        selected_groups = {train_groups[j] for j in rng.permutation(len(train_groups))[:round(0.9 * len(train_groups))]}
        fit = np.array([i for i in train if groups[i] in selected_groups])
        scaler = StandardScaler().fit(face["clean"][fit])
        full = {view: scaler.transform(face[view]) for view in FACE_VIEWS}
        for name, columns in rank_features(full["clean"][fit], full["s1"][fit], y[fit]).items():
            training = np.vstack([full[view][fit][:, columns] for view in ("clean", "s1")])
            tests = [full[view][test][:, columns] for view in FACE_VIEWS]
            for view, probabilities in zip(FACE_VIEWS, probe(y[fit], training, tests), strict=True):
                predictions[name, view].append(probabilities)
            for view in FACE_VIEWS[1:]:
                change = full[view][test][:, columns] - full["clean"][test][:, columns]
                drifts[name, view].append(np.sqrt(np.mean(change ** 2, axis=1)))

        upper_features = {
            "Upper-face appearance": face["upper_micro"][:, :768],
            "Upper-face temporal statistics": face["upper_micro"][:, 768:2304],
            "Upper-face optical flow and pose": face["flow"],
        }
        for name, feature in upper_features.items():
            scaler = StandardScaler().fit(feature[fit])
            [probabilities] = probe(y[fit], scaler.transform(feature[fit]), [scaler.transform(feature[test])])
            predictions[name, "single cached view"].append(probabilities)

        scaler = StandardScaler().fit(audio[0][fit])
        x_clean, x_muffled = [scaler.transform(view) for view in audio]
        for view, probabilities in zip(("clean", "muffled"),
                                       probe(y[fit], x_clean[fit], [x_clean[test], x_muffled[test]]), strict=True):
            predictions["HuBERT audio", view].append(probabilities)
        drifts["HuBERT audio", "muffled"].append(np.sqrt(np.mean((x_clean[test] - x_muffled[test]) ** 2, axis=1)))
        print(f"Finished seed {seed} using {len(fit)} train clips", flush=True)

    lines = [
        "# Stable sentiment signal probe", "",
        f"Three seeds ({', '.join(map(str, SEEDS))}) using 90% of official training source-video groups per seed.",
        f"Training pool CMU-MOSEI ({len(train):,}). Test set CMU-MOSEI and MELD ({len(test):,}). MELD is transfer evaluation.",
        "All probes predict binary sentiment with logistic regression and use training-only scaling.",
        "The facial selection scores use training clean/S1 pairs. Signal is the absolute difference between class means "
        "averaged over the two views. Drift is the per-feature RMS clean-to-S1 change in units of training clean standard deviation.",
        "The combined score divides signal by drift plus 0.25. All full-face probes train on clean plus S1 with equal weight.",
        "N95 and dark cloth are held out of feature selection and fitting. The upper-face features have one cached view "
        "per clip, so these probes measure utility rather than empirical mask stability.",
        "The HuBERT probe trains on clean audio and tests on both clean and low-pass-filtered versions.",
        "The modalities are evaluated without transcripts or quality metadata.", "",
    ]
    rng = np.random.default_rng(42)
    for dataset in ("Pooled", "CMU-MOSEI", "MELD"):
        keep = np.ones(len(test), dtype=bool) if dataset == "Pooled" else datasets[test] == dataset
        labels = y[test][keep]
        lines.extend([
            f"## {dataset} ({len(labels):,} clips)", "",
            "| Signal | View | Acc-2 | UAR (seed SD) | Macro-F1 | ECE | Median paired RMS drift |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for (name, view), values in predictions.items():
            per_seed = np.array([metrics(labels, v[keep]) for v in values])
            acc, uar, f1, ece = per_seed.mean(0)
            sd = per_seed[:, 1].std(ddof=1)
            key = (name, view)
            drift = f"{np.median(np.mean(drifts[key], axis=0)[keep]):.2f}" if key in drifts else "—"
            lines.append(f"| {name} | {view} | {acc:.3f} | {uar:.3f} ({sd:.3f}) | {f1:.3f} | {ece:.3f} | {drift} |")

        lines.extend(["", "| Paired comparisons | UAR difference in points | Accuracy difference in points (95% CI) |",
                      "|---|---:|---:|"])
        subset_groups = [groups[i] for i in test[keep]]
        comparisons = [
            ("Sentiment and stability (64)", view, baseline, view)
            for view in ("s3", "dark")
            for baseline in ("Sentiment alone (64)", "All full-face features")
        ]
        comparisons.append(("HuBERT audio", "muffled", "HuBERT audio", "clean"))
        for candidate, view, baseline, reference in comparisons:
            a = np.array(predictions[candidate, view])[:, keep]
            b = np.array(predictions[baseline, reference])[:, keep]
            uar_delta = 100 * np.mean([metrics(labels, p)[1] - metrics(labels, q)[1]
                                      for p, q in zip(a, b, strict=True)])
            paired_delta = 100 * (((a >= 0.5) == labels).astype(float) - ((b >= 0.5) == labels)).mean(0)
            delta, lo, hi = cluster_ci(paired_delta, subset_groups, rng)
            lines.append(f"| {candidate}, {view} vs. {baseline}, {reference} | {uar_delta:+.2f} "
                         f"| {delta:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        lines.append("")
    lines.append("The intervals are exploratory source-group bootstrap intervals across test utterances, "
                 "with effects averaged over the three training seeds.")
    RESULT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {RESULT}", flush=True)


if __name__ == "__main__":
    main()
