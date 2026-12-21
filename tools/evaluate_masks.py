"""Verify the two saved sets of segmentation predictions on CPU."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image


DATA = Path(__file__).resolve().parents[1] / "experiments" / "model_comparison"
MODELS = ("original", "tuned")
TEMPLATES = {"object_name", "attribute_object", "instruction"}


def load_mask(path):
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.shape != (480, 640):
        raise ValueError(f"{path.name}: unexpected mask shape {mask.shape}")
    return mask != 0


def mask_iou(prediction, target):
    intersection = np.count_nonzero(prediction & target)
    union = np.count_nonzero(prediction | target)
    return intersection / max(1, union)


def check_score(actual, expected, label):
    if not math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: computed {actual:.12f}, recorded {expected}")


def verify_pairs(rows, dataset, targets):
    expected = dataset["expected_requests_per_weight"]
    if len(rows) != expected or len({row["sample_id"] for row in rows}) != expected:
        raise ValueError(f"Expected {expected} distinct paired requests")

    layouts = defaultdict(set)
    prompts = defaultdict(set)
    for index, row in enumerate(rows):
        if int(row["index"]) != index:
            raise ValueError(f"Unexpected prediction index at row {index}")
        view = row["view"]
        if len(view) != 10 or not all(c in "0123456789abcdef" for c in view):
            raise ValueError(f"Unexpected view ID at row {index}")
        layouts[row["layout"]].add(view)
        prompts[view, row["target"]].add(row["template"])

    views = set().union(*layouts.values())
    if len(layouts) != dataset["layouts"] or len(views) != dataset["expected_images"]:
        raise ValueError("Unexpected number of layouts or views")
    if any(len(group) != dataset["views_per_layout"] for group in layouts.values()):
        raise ValueError("Incomplete layout")
    for view in views:
        for target in targets:
            if prompts[view, target] != TEMPLATES:
                raise ValueError(f"Incomplete prompt set for {view}/{target}")


def evaluate(rows, model, reference, ground_truth):
    scores = defaultdict(list)
    for row in rows:
        target = row["target"]
        key = (row["view"], target)
        if key not in ground_truth:
            ground_truth[key] = load_mask(DATA / "masks" / "gt" / f"{row['view']}_{target}.png")
        name = f"{int(row['index']):04d}.png"
        prediction = load_mask(DATA / "masks" / model / name)
        iou = mask_iou(prediction, ground_truth[key])
        check_score(iou, row[f"{model}_iou"], f"{model}/{name}")
        scores[row["layout"], target].append(iou)

    # Average the six prompts/views within each (layout, target) first.
    by_target = defaultdict(list)
    for (_, target), values in scores.items():
        by_target[target].append(mean(values))
    result = {target: mean(values) for target, values in by_target.items()}
    for target, metrics in reference["per_target"].items():
        check_score(result[target], metrics["iou"], f"{model}/{target}")
    result["macro"] = mean(result.values())
    check_score(result["macro"], reference["macro"]["iou"], f"{model}/macro")
    return result


def main():
    protocol = json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))
    with (DATA / "pairs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    weights = protocol["weights"]
    targets = list(weights["original"]["per_target"])
    verify_pairs(rows, protocol["dataset"], targets)
    ground_truth = {}
    results = {
        model: evaluate(rows, model, weights[model], ground_truth)
        for model in MODELS
    }

    print(f"{'Mask IoU':<20}{'Original':>10}{'Tuned':>10}")
    for label in targets + ["macro"]:
        print(f"{label:<20}{results['original'][label]:>10.4f}{results['tuned'][label]:>10.4f}")
    print(f"{len(rows)} pairs | {len(rows) * len(MODELS)} predictions | {len(ground_truth)} GT masks")
    print("Verification: PASS")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Verification failed: {error}") from error
