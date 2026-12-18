"""Compare two equal-area occlusion locations in the frozen TMC benchmark."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from extract_equal_area_faces import DEFAULT_CACHE, PATCH_HEIGHT, PATCH_WIDTH, VIEWS
from run_submission_benchmark import (
    CONDITIONS, ROOT, STEM, Inputs, infer, load_data, paired_uar_interval, scores, train_model,
)


def write_report(stem, ids, labels, datasets, groups, predictions, settings, skipped, anchor_error):
    summaries = {}
    lines = [
        "# Equal-area eye versus mouth occlusion", "",
        f"Evaluated {len(ids)} official test clips with three frozen TMC replicas reconstructed from the manuscript "
        f"training recipe. Cached S1 predictions were reproduced on the matched clips "
        f"(maximum absolute probability difference {anchor_error:.2g}).",
        f"The test sample was drawn before collecting predictions. The face cache contained {len(skipped)} "
        "clips with no successful decode/detection; these clips are excluded from all views.",
        "Each example uses the same frames, filtered audio and Whisper transcript in all comparisons.",
        f"Each patch covers exactly {PATCH_WIDTH} × {PATCH_HEIGHT} pixels of the 224 × 224 aligned crop. "
        "The identical blue pleated or solid dark patch is placed at the eye midpoint or mouth midpoint. "
        "This compares two regions under controlled rectangular occlusion.",
        f"The new views use up to {settings['frames']} sampled frames per clip, including their re-encoded clean baseline. "
        "The TMC classifiers use the manuscript feature pipeline, and the matched control views are test-only.",
        "The paired intervals resample source videos or dialogues and average across seeds.", "",
    ]
    names = {
        "clean": "Re-encoded clean",
        "mouth_blue": "Blue, mouth",
        "eyes_blue": "Blue, eyes",
        "mouth_dark": "Dark, mouth",
        "eyes_dark": "Dark, eyes",
    }
    for dataset in ("Pooled sampled clips", "CMU-MOSEI", "MELD"):
        keep = np.ones(len(ids), dtype=bool) if dataset.startswith("Pooled") else datasets == dataset
        y, g = labels[keep], groups[keep]
        pred = {key: value[:, keep] for key, value in predictions.items()}
        lines.extend([f"## {dataset} ({len(y)} clips, {len(set(g))} source groups)", "",
                      "| View | Acc-2 | UAR | Macro-F1 | ECE |",
                      "|---|---:|---:|---:|---:|"])
        for view in VIEWS:
            metrics = [scores(y, p) for p in pred[view]]
            result = {name: float(np.mean([m[name] for m in metrics])) for name in metrics[0]}
            lines.append(f"| {names[view]} | {result['acc2']:.3f} | {result['uar']:.3f} "
                         f"| {result['macro_f1']:.3f} | {result['ece']:.3f} |")
        lines.extend(["", "| Contrast | Paired UAR difference in points (95% CI) |", "|---|---:|"])
        contrasts = {
            "Mouth minus eyes, blue": (pred["mouth_blue"], pred["eyes_blue"]),
            "Mouth minus eyes, dark": (pred["mouth_dark"], pred["eyes_dark"]),
            "Mouth minus eyes, both appearances": (
                np.concatenate((pred["mouth_blue"], pred["mouth_dark"])),
                np.concatenate((pred["eyes_blue"], pred["eyes_dark"])),
            ),
            "Mouth minus clean, both appearances": (
                np.concatenate((pred["mouth_blue"], pred["mouth_dark"])),
                np.concatenate((pred["clean"], pred["clean"])),
            ),
            "Eyes minus clean, both appearances": (
                np.concatenate((pred["eyes_blue"], pred["eyes_dark"])),
                np.concatenate((pred["clean"], pred["clean"])),
            ),
        }
        summaries[dataset] = {}
        for title, (a, b) in contrasts.items():
            d, lo, hi = 100 * np.array(paired_uar_interval(y, g, a, b))
            summaries[dataset][title] = [d, lo, hi]
            lines.append(f"| {title} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        lines.append("")
    lines.append("A negative mouth-minus-eyes estimate means the mouth occlusion is more damaging. "
                 "The pooled rows use a balanced-by-corpus sample before decode exclusions, rather than the original corpus proportions.")
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(dict(
        protocol=settings, skipped=skipped, anchor_error=anchor_error, paired_uar_points=summaries,
    ), indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(stem.with_suffix(".npz"), sample_id=ids, label=labels, dataset=datasets,
                        source_group=groups, views=VIEWS, probabilities=np.stack(list(predictions.values()), axis=1))
    print(f"Wrote {stem}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--benchmark", type=Path, default=STEM)
    parser.add_argument("--output", type=Path, default=ROOT / "research/results/equal_area_faces")
    args = parser.parse_args()
    settings = json.loads((args.cache / "protocol.json").read_text())
    selected = (args.cache / "sample_ids.txt").read_text().splitlines()
    failed_path = args.cache / "failed_ids.txt"
    failed = failed_path.read_text().splitlines() if failed_path.exists() else []
    present, views = [], {view: [] for view in VIEWS}
    for sample_id in selected:
        path = args.cache / f"{sample_id}.npz"
        if not path.is_file():
            if sample_id not in failed:
                raise ValueError(f"Feature extraction is incomplete for {sample_id}")
            continue
        with np.load(path) as data:
            for view in VIEWS:
                views[view].append(data[view])
        present.append(sample_id)
    extra = {"equal_area_" + key: np.stack(features) for key, features in views.items()}

    recipe = json.loads(args.benchmark.with_suffix(".json").read_text())
    settings["seeds"] = recipe["seeds"]
    torch.set_num_threads(2)
    ids, datasets, labels, emotion, groups, fit, _, val, test, t, a, v, _ = load_data((present, extra))
    matches = {s: i for i, s in enumerate(ids)}
    index = np.array([matches[s] for s in present])
    if not set(index) <= set(test) or len(set(datasets[index])) != 2:
        raise ValueError("Both official test corpora are required")
    inputs = Inputs(t, a, v, torch.device("cpu"))
    training = SimpleNamespace(width=recipe["model_width"], epochs=recipe["epochs"], batch_size=recipe["batch_size"])

    anchor_name = "Filtered audio + Whisper + S1"
    with np.load(args.benchmark.with_suffix(".npz")) as saved:
        original = {s: i for i, s in enumerate(saved["sample_id"])}
        if not np.array_equal(saved["seeds"], settings["seeds"]):
            raise ValueError("Archived probability seeds differ from the training recipe")
        anchor = saved["probabilities"][:, saved["model"].tolist().index("TMC"),
                                        saved["condition"].tolist().index(anchor_name)]
        anchor = anchor[:, [original[s] for s in present]]
    predictions = {view: [] for view in VIEWS}
    anchor_error = 0.
    for run, seed in enumerate(settings["seeds"]):
        model = train_model("TMC", seed, inputs, fit, val, labels, emotion, training)
        reproduced = infer(model, inputs, index, CONDITIONS[anchor_name])
        anchor_error = max(anchor_error, float(np.max(np.abs(anchor[run] - reproduced))))
        if not np.allclose(anchor[run], reproduced, atol=1e-4, rtol=1e-4):
            raise RuntimeError(f"Manuscript checkpoint reconstruction failed for seed {seed} (max error {anchor_error:g})")
        for view in VIEWS:
            predictions[view].append(infer(model, inputs, index, ("equal_area_" + view, "muffled", "whisper")))
    write_report(args.output, ids[index], labels[index], datasets[index], groups[index],
                 {key: np.stack(value) for key, value in predictions.items()}, settings, failed, anchor_error)


if __name__ == "__main__":
    main()
