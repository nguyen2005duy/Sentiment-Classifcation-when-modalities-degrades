"""Build manuscript tables and paired comparisons from the benchmark outputs."""

from pathlib import Path
import json

import numpy as np


PAPER = Path(__file__).resolve().parent
RESULTS = PAPER.parent / "results"
PRIMARY = "Filtered audio + Whisper + S1"
TABLE_MODELS = ("Softmax", "Temperature-scaled softmax", "TMC", "EF-TMC", "Evidential hybrid")
DATASETS = ("Pooled", "CMU-MOSEI", "MELD")


def paired_interval(groups, differences, strata, rng=None, draws=False):
    _, clusters = np.unique(groups, return_inverse=True)
    n = clusters.max() + 1
    rng = np.random.default_rng(42) if rng is None else rng
    sample = rng.integers(n, size=(2000, n))
    boot = np.zeros(len(sample))
    point = 0.
    for keep in strata:
        count = np.bincount(clusters[keep], minlength=n)
        total = np.bincount(clusters[keep], weights=differences[keep], minlength=n)
        denominator = count[sample].sum(1)
        boot += np.divide(total[sample].sum(1), denominator,
                          out=np.full(len(sample), np.nan), where=denominator != 0)
        point += differences[keep].mean()
    if draws:
        return point / len(strata), boot / len(strata)
    return np.array([point, *np.nanpercentile(boot, [2.5, 97.5])]) / len(strata)


def compare(labels, groups, a, b, score):
    if score == "uar":
        differences = ((a.argmax(-1) == labels).astype(float) - (b.argmax(-1) == labels)).mean(0)
        strata = (labels == 0, labels == 1)
    else:
        row = np.arange(len(labels))
        differences = (np.log(np.clip(b[:, row, labels], 1e-8, 1))
                       - np.log(np.clip(a[:, row, labels], 1e-8, 1))).mean(0)
        strata = (np.ones(len(labels), dtype=bool),)
    return paired_interval(groups, differences, strata)


def main():
    report = json.loads((RESULTS / "submission_benchmark.json").read_text())
    with np.load(RESULTS / "submission_benchmark.npz") as saved:
        probability = saved["probabilities"]
        labels, ds, groups = saved["label"], saved["dataset"], saved["source_group"]
        models, conditions = saved["model"].tolist(), saved["condition"].tolist()
    expected = (len(report["seeds"]), len(models), len(conditions), len(labels), 2)
    if probability.shape != expected or not np.isfinite(probability).all() or not np.allclose(probability.sum(-1), 1):
        raise ValueError("Invalid saved predictions")
    table = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Binary sentiment with surgical-mask simulation, filtered audio, and Whisper text. Entries show UAR / macro-F1 / ECE.}",
             r"\label{tab:main}", r"\begin{tabular}{lccc}", r"\toprule",
             r"Model & Pooled & CMU-MOSEI & MELD \\", r"\midrule"]
    for name in TABLE_MODELS:
        values = []
        for dataset in DATASETS:
            m = report["metrics"][dataset][name][PRIMARY]
            values.append(" / ".join(f"{m[key]['mean']:.3f}" for key in ("uar", "macro_f1", "ece")))
        table.append(" & ".join([name, *values]) + r" \\")
    table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])

    contrasts = [
        ("S1 face vs. face absent", "TMC", PRIMARY, "TMC", "Filtered audio + Whisper, face absent", "uar"),
        ("Clean face vs. face absent", "TMC", "Filtered audio + Whisper", "TMC", "Filtered audio + Whisper, face absent", "uar"),
        ("S1 vs. clean face", "TMC", PRIMARY, "TMC", "Filtered audio + Whisper", "uar"),
        ("S1 vs. clean face with original audio and reference text", "TMC", "Vision only degraded", "TMC", "Reference clean", "uar"),
        ("TMC vs. temperature scaling at S1", "TMC", PRIMARY, "Temperature-scaled softmax", PRIMARY, "nll"),
    ]
    lines = ["# Paired manuscript contrasts", "",
             "Differences use the saved predictions and paired source-group bootstrap intervals. "
             "UAR is shown in percentage points. Negative NLL favors the first model.", "",
             "The exploratory interaction subtracts the S1-minus-clean-face difference with original "
             "audio and reference text from the same difference with filtered audio and Whisper text. "
             "A negative interaction indicates a larger mask penalty under degraded speech inputs.", ""]
    cells = (PRIMARY, "Filtered audio + Whisper", "Vision only degraded", "Reference clean")
    tmc = probability[:, models.index("TMC"), [conditions.index(cell) for cell in cells]]
    both, speech, vision, reference = (tmc.argmax(-1) == labels).mean(0)
    interaction = (both - speech) - (vision - reference)
    for dataset in DATASETS:
        keep = np.ones(len(labels), dtype=bool) if dataset == "Pooled" else ds == dataset
        lines += [f"## {dataset}", "", "| Contrast | Metric | Difference (95% CI) |", "|---|---|---:|"]
        for title, a, ac, b, bc, score in contrasts:
            first = probability[:, models.index(a), conditions.index(ac)][:, keep]
            second = probability[:, models.index(b), conditions.index(bc)][:, keep]
            stats = compare(labels[keep], groups[keep], first, second, score) * (100 if score == "uar" else 1)
            lines.append(f"| {title} | {score.upper()} | {stats[0]:+.3f} [{stats[1]:+.3f}, {stats[2]:+.3f}] |")
        d, lo, hi = 100 * paired_interval(groups[keep], interaction[keep], (labels[keep] == 0, labels[keep] == 1))
        lines.append(f"| Extra S1 penalty with filtered audio and Whisper | UAR | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        lines.append("")
    lines += ["## Cross-corpus difference in masked-video benefit", "",
              "Each benefit compares S1 with absent video under fixed filtered audio and Whisper. "
              "The last column subtracts MELD benefit from CMU-MOSEI benefit in UAR points. "
              "The exploratory 95% intervals use 2,000 independent source-group draws within each corpus, "
              "paired across conditions. The mixture reuses the component models. Temperature scaling preserves argmax.", "",
              "| Model | CMU-MOSEI | MELD | Difference (95% CI) |", "|---|---:|---:|---:|"]
    for name in TABLE_MODELS:
        if name == "Temperature-scaled softmax":
            continue
        rng = np.random.default_rng(417)
        scores = probability[:, models.index(name)]
        correct = (scores.argmax(-1) == labels).mean(0)
        effect = 100 * (correct[conditions.index(PRIMARY)] -
                        correct[conditions.index("Filtered audio + Whisper, face absent")])
        estimates = []
        for corpus in DATASETS[1:]:
            keep = ds == corpus
            estimates.append(paired_interval(groups[keep], effect[keep],
                             (labels[keep] == 0, labels[keep] == 1), rng, draws=True))
        (a, ba), (b, bb) = estimates
        lo, hi = np.nanpercentile(ba - bb, [2.5, 97.5])
        lines.append(f"| {name} | {a:+.2f} | {b:+.2f} | {a-b:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    lines.append("")
    wer_path = RESULTS / "paired_whisper_wer.json"
    if wer_path.exists():
        wer = json.loads(wer_path.read_text())
        table += [r"\begin{table}[t]", r"\centering",
                  r"\caption{Paired Whisper control on a test subset using the same CPU decoder in all views.}",
                  r"\label{tab:wer}", r"\begin{tabular}{lrr}", r"\toprule",
                  r"Waveform & WER (\%) & $\Delta$ vs. clean (pts) \\", r"\midrule"]
        labels = {"clean": "Original", "filtered": "Filtered", "clean+5dB": r"Original + 5\,dB noise",
                  "filtered+5dB": r"Filtered + 5\,dB noise"}
        for name, metrics in wer["metrics"]["Pooled"].items():
            table.append(f"{labels[name]} & {100*metrics['wer']:.1f} & {100*metrics['delta_from_clean']:+.1f}" + r" \\")
        table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (PAPER / "submission_tables.tex").write_text("\n".join(table), encoding="utf-8")
    (RESULTS / "submission_contrasts.md").write_text("\n".join(lines), encoding="utf-8")
    equal_area_path = RESULTS / "equal_area_faces.json"
    if equal_area_path.exists():
        equal_area = json.loads(equal_area_path.read_text())["paired_uar_points"]
        region_table = [r"\begin{table*}[t]", r"\centering",
                        r"\caption{Paired UAR difference in percentage points for mouth occlusion minus eye occlusion, with 95\% source-group intervals.}",
                        r"\label{tab:region}", r"\begin{tabular}{lccc}", r"\toprule",
                        r"Corpus & Blue patch & Dark patch & Mean across appearances \\", r"\midrule"]
        for corpus, contrasts_by_corpus in equal_area.items():
            row = [corpus]
            for appearance in ("blue", "dark", "both appearances"):
                value, lower, upper = contrasts_by_corpus[f"Mouth minus eyes, {appearance}"]
                row.append(f"${value:+.2f} [{lower:+.2f}, {upper:+.2f}]$")
            region_table.append(" & ".join(row) + r" \\")
        region_table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
        (PAPER / "equal_area_table.tex").write_text("\n".join(region_table), encoding="utf-8")


if __name__ == "__main__":
    main()
