#!/usr/bin/env python
import argparse
import json
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def _ensure_cocoeval_params_for_torch_load():
    try:
        import pycocotools.cocoeval  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    pycocotools = types.ModuleType("pycocotools")
    cocoeval = types.ModuleType("pycocotools.cocoeval")
    cocoeval.Params = type("Params", (), {})
    sys.modules["pycocotools"] = pycocotools
    sys.modules["pycocotools.cocoeval"] = cocoeval


def _mean_valid(values):
    values = values[values > -1]
    if values.size == 0:
        return None
    return float(np.mean(values))


def _std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return float(np.std(values))


def _mean(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return float(np.mean(values))


def _fmt(value, digits=4):
    return "nan" if value is None else f"{value:.{digits}f}"


def _find_index(values, target, default=-1):
    values = np.asarray(values)
    matches = np.where(np.isclose(values, target))[0]
    if len(matches) == 0:
        return default
    return int(matches[0])


def load_categories(annotation_file):
    data = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    return [
        {"id": int(item["id"]), "name": item["name"]}
        for item in sorted(data["categories"], key=lambda x: x["id"])
    ]


def annotation_stats(annotation_file):
    data = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    categories = {int(item["id"]): item["name"] for item in data["categories"]}
    counters = {
        category_id: {
            "category_id": category_id,
            "category": name,
            "annotations": 0,
            "small": 0,
            "medium": 0,
            "large": 0,
            "mean_area": 0.0,
            "mean_w": 0.0,
            "mean_h": 0.0,
        }
        for category_id, name in categories.items()
    }

    sums = {category_id: Counter() for category_id in categories}
    for ann in data["annotations"]:
        category_id = int(ann["category_id"])
        x, y, w, h = ann["bbox"]
        area = float(ann.get("area", w * h))
        item = counters[category_id]
        item["annotations"] += 1
        if area < 32 * 32:
            item["small"] += 1
        elif area < 96 * 96:
            item["medium"] += 1
        else:
            item["large"] += 1
        sums[category_id]["area"] += area
        sums[category_id]["w"] += float(w)
        sums[category_id]["h"] += float(h)

    for category_id, item in counters.items():
        n = item["annotations"]
        if n > 0:
            item["mean_area"] = sums[category_id]["area"] / n
            item["mean_w"] = sums[category_id]["w"] / n
            item["mean_h"] = sums[category_id]["h"] / n

    return {
        "images": len(data["images"]),
        "annotations": len(data["annotations"]),
        "categories": [counters[key] for key in sorted(counters)],
    }


def eval_metrics(eval_file, categories):
    _ensure_cocoeval_params_for_torch_load()
    data = torch.load(eval_file, map_location="cpu")
    precision = data["precision"]
    recall = data["recall"]

    # COCOeval arrays are [iou, recall, class, area, max_det].
    area_idx = 0
    max_det_idx = 2 if precision.shape[-1] > 2 else precision.shape[-1] - 1
    iou50_idx = 0
    iou75_idx = 5 if precision.shape[0] > 5 else _find_index(np.linspace(0.5, 0.95, precision.shape[0]), 0.75, 0)

    overall = {
        "ap": _mean_valid(precision[:, :, :, area_idx, max_det_idx]),
        "ap50": _mean_valid(precision[iou50_idx, :, :, area_idx, max_det_idx]),
        "ap75": _mean_valid(precision[iou75_idx, :, :, area_idx, max_det_idx]),
        "ar100": _mean_valid(recall[:, :, area_idx, max_det_idx]),
    }

    per_class = []
    for class_idx, category in enumerate(categories):
        per_class.append({
            "category_id": category["id"],
            "category": category["name"],
            "ap": _mean_valid(precision[:, :, class_idx, area_idx, max_det_idx]),
            "ap50": _mean_valid(precision[iou50_idx, :, class_idx, area_idx, max_det_idx]),
            "ap75": _mean_valid(precision[iou75_idx, :, class_idx, area_idx, max_det_idx]),
            "ar100": _mean_valid(recall[:, class_idx, area_idx, max_det_idx]),
        })

    return {"overall": overall, "per_class": per_class}


def summarize_runs(run_root, categories):
    runs = []
    for run_dir in sorted(Path(run_root).iterdir()):
        if not run_dir.is_dir():
            continue
        eval_file = run_dir / "test" / "eval.pth"
        if not eval_file.exists():
            continue
        metrics = eval_metrics(eval_file, categories)
        runs.append({
            "run": run_dir.name,
            "eval_file": str(eval_file),
            "metrics": metrics,
        })
    return runs


def aggregate_runs(runs, categories):
    overall = {}
    for metric in ["ap", "ap50", "ap75", "ar100"]:
        values = [run["metrics"]["overall"][metric] for run in runs]
        overall[metric] = {"mean": _mean(values), "std": _std(values)}

    per_class = []
    for class_idx, category in enumerate(categories):
        item = {"category_id": category["id"], "category": category["name"]}
        for metric in ["ap", "ap50", "ap75", "ar100"]:
            values = [run["metrics"]["per_class"][class_idx][metric] for run in runs]
            item[metric] = {"mean": _mean(values), "std": _std(values)}
        per_class.append(item)

    return {"overall": overall, "per_class": per_class}


def print_summary(runs, aggregate, dataset_stats):
    print(f"Runs: {len(runs)}")
    print("\nOverall test metrics")
    print(" run                 AP      AP50    AP75    AR100")
    for run in runs:
        metrics = run["metrics"]["overall"]
        print(
            f" {run['run']:<18} "
            f"{_fmt(metrics['ap']):>7} "
            f"{_fmt(metrics['ap50']):>7} "
            f"{_fmt(metrics['ap75']):>7} "
            f"{_fmt(metrics['ar100']):>8}"
        )
    overall = aggregate["overall"]
    print(
        f" {'mean':<18} "
        f"{_fmt(overall['ap']['mean']):>7} "
        f"{_fmt(overall['ap50']['mean']):>7} "
        f"{_fmt(overall['ap75']['mean']):>7} "
        f"{_fmt(overall['ar100']['mean']):>8}"
    )
    print(
        f" {'std':<18} "
        f"{_fmt(overall['ap']['std']):>7} "
        f"{_fmt(overall['ap50']['std']):>7} "
        f"{_fmt(overall['ap75']['std']):>7} "
        f"{_fmt(overall['ar100']['std']):>8}"
    )

    print("\nPer-class test metrics, mean +/- std")
    print(" category              AP          AP50        AP75        AR100")
    for item in aggregate["per_class"]:
        print(
            f" {item['category']:<18} "
            f"{_fmt(item['ap']['mean']):>7}+/-{_fmt(item['ap']['std']):<7} "
            f"{_fmt(item['ap50']['mean']):>7}+/-{_fmt(item['ap50']['std']):<7} "
            f"{_fmt(item['ap75']['mean']):>7}+/-{_fmt(item['ap75']['std']):<7} "
            f"{_fmt(item['ar100']['mean']):>7}+/-{_fmt(item['ar100']['std']):<7}"
        )

    print("\nDataset annotation stats")
    for split, stats in dataset_stats.items():
        print(f" [{split}] images={stats['images']} annotations={stats['annotations']}")
        print(" category             ann   small medium large  mean_area mean_w mean_h")
        for item in stats["categories"]:
            print(
                f" {item['category']:<18} "
                f"{item['annotations']:>5} "
                f"{item['small']:>6} "
                f"{item['medium']:>6} "
                f"{item['large']:>5} "
                f"{item['mean_area']:>10.1f} "
                f"{item['mean_w']:>6.1f} "
                f"{item['mean_h']:>6.1f}"
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize NEU-DET RT-DETR repeated experiment results.")
    parser.add_argument("--run-root", default="output/neudet811_seed42_repeat")
    parser.add_argument("--dataset-root", default="../NEU-DET-COCO-811")
    parser.add_argument("--output", default=None, help="summary json path; default: <run-root>/analysis_summary.json")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    annotation_dir = dataset_root / "annotations"
    test_ann = annotation_dir / "instances_test2017.json"
    categories = load_categories(test_ann)

    runs = summarize_runs(args.run_root, categories)
    if not runs:
        raise FileNotFoundError(f"No run test eval.pth files found under {args.run_root}")

    dataset = {
        split: annotation_stats(annotation_dir / f"instances_{split}2017.json")
        for split in ["train", "val", "test"]
    }
    aggregate = aggregate_runs(runs, categories)
    summary = {
        "run_root": args.run_root,
        "dataset_root": str(dataset_root),
        "runs": runs,
        "aggregate": aggregate,
        "dataset": dataset,
    }

    print_summary(runs, aggregate, dataset)

    output = Path(args.output) if args.output else Path(args.run_root) / "analysis_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {output}")


if __name__ == "__main__":
    main()
