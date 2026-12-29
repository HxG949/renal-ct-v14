"""Check the published Dev8 aggregates using the Python standard library."""
import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


def check_metrics(table, records):
    data = rows(table)
    check(len(data), len(records), table)
    for row, record in zip(data, records):
        check(row, {k: str(v) for k, v in record.items()}, record["method"])
    return {r["method"]: r for r in records}


def main():
    summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    splits = rows("split_summary.csv")
    for row in splits:
        check(int(row["positive"]) + int(row["negative"]), int(row["ct_slices"]), row["dataset"])
    dev, = [r for r in splits if r["role"] == "development"]
    check((int(dev["case_ids"]), int(dev["ct_slices"]), int(dev["positive"])), (8, 611, 129), "Dev8")
    check(summary["slices"], int(dev["ct_slices"]), "CT slices")

    det = check_metrics("detection_summary.csv", summary["detection"])
    for method, row in det.items():
        tp, fp, fn = (row[k] for k in ("tp", "fp", "fn"))
        check(tp + fn, int(dev["positive"]), method)
        check(row["slices"], summary["slices"], method)
        expected = dict(precision=tp / (tp + fp), recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn))
        for key, value in expected.items():
            check(isclose(row[key], value, rel_tol=1e-12), True, f"{method} {key}")
    final = det["final"]
    check(final["tp"] + final["fp"], summary["final_boxes"], "final boxes")

    areas = rows("dev8_slice_area.csv")
    for stage in ("baseline", "tta_local", "supported", "supported_stable", "final"):
        group = [r for r in areas if r["stage"] == stage]
        check(sorted(r["area_px"] for r in group), ["0", "1-255", "256+"], stage)
        for key in ("tp", "fp", "fn", "slices"):
            check(sum(int(r[key]) for r in group), det[stage][key], f"{stage} {key}")
        for row in group:
            positives = 0 if row["area_px"] == "0" else int(row["slices"])
            check(int(row["tp"]) + int(row["fn"]), positives, stage)
            check(0 <= int(row["missed_without_box"]) <= int(row["fn"]), True, stage)

    seg = check_metrics("segmentation_summary.csv", summary["segmentation"])
    for method, row in seg.items():
        dice = 2 * row["intersection"] / (row["gt"] + row["pred"])
        check(isclose(row["pooled"], dice, rel_tol=1e-12), True, f"{method} pooled Dice")

    training = rows("training/positive_counts.csv")
    for split in (r for r in splits if r["role"] == "train"):
        for stage, field in (("baseline", "A_tiles"), ("filtered", "B_tiles")):
            row, = [r for r in training if r["dataset"] == split["dataset"] and r["stage"] == stage]
            check(int(row["positive_tiles"]) + int(row["negative_tiles"]), int(row["tiles"]), stage)
            check(row["tiles"], split[field], f"{split['dataset']} {stage}")

    print(f"Dev8: {final['tp']}/129 matched slices, {final['fp']} false-positive boxes")
    print(f"Recall {final['recall']:.2%} | Precision {final['precision']:.2%} | F1 {final['f1']:.2%}")
    print(f"Pooled Dice {seg['v2_clean']['pooled']:.4f}")
    print("Aggregate checks passed. Patient-level Dice requires individual volumes.")


if __name__ == "__main__":
    main()
