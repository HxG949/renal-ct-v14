"""Run a trained YOLO on one or more NIfTI volumes, optionally followed by SAM and STL."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

from .detect import Profile, UltralyticsDetector, detect
from .volume import Scan, refine, save_surface, score


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")


def aggregate(items):
    def ratio(a, b):
        return a/b if b else None
    result = {"detection": {}, "segmentation": {}}
    for name in items[0]["detection"]:
        rows = [item["detection"][name] for item in items]
        t, f, n = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
        result["detection"][name] = dict(tp=t, fp=f, fn=n, recall=ratio(t, t+n),
            precision=ratio(t, t+f), f1=ratio(2*t, 2*t+f+n))
    for name in items[0]["segmentation"]:
        rows = [item["segmentation"][name] for item in items]
        dice = [r["dice"] for r in rows if r["dice"] is not None]
        pooled = ratio(2*sum(r["intersection"] for r in rows), sum(r["gt"]+r["pred"] for r in rows))
        result["segmentation"][name] = dict(pooled=pooled, mean_3d=ratio(sum(dice), len(dice)),
                                             defined_volumes=len(dice))
    return result


def run_case(ct, label, out, cfg, detector, segmenter, assume_mm=False, mesh=True):
    scan = Scan(ct, cfg.layout)
    scale = scan.mm or (1 if assume_mm else None)
    if segmenter and not scale and (cfg.refine_mm or mesh):
        raise ValueError("Missing spatial units. Confirm the scale before using --assume-mm.")
    out.mkdir()
    stages, rechecked = detect(scan.data, detector, cfg)
    write(out/"detections.json", {"stages": stages, "rechecked": rechecked})
    result = dict(ct_sha256=sha(ct), shape=list(scan.source.shape), layout=cfg.layout,
                  working_shape=list(scan.data.shape), working_affine=scan.working_affine.tolist(),
                  spatial_units=scan.units, rechecked=len(rechecked),
                  boxes={k: sum(map(len, v)) for k, v in stages.items()})
    masks = {}
    if segmenter:
        raw, prompts = segmenter(scan.data, stages["final"])
        write(out/"prompts.json", prompts)
        clean = refine(raw, scan.working_affine[:3, :3] * (scale or 1), cfg.refine_mm)
        masks = {"raw": raw, "refined": clean}
        for key, mask in masks.items():
            scan.save(out/(key+".nii.gz"), mask)
        result["foreground_points"] = sum(p["point"] is not None for p in prompts)
        result["foreground_voxels"] = int(clean.sum())
        if mesh:
            affine = scan.source.affine.copy()
            affine[:3] *= scale
            result["triangles"] = save_surface(out/"surface.stl", scan.restore(clean), affine)
    # Labels enter only after detection, segmentation and geometry export.
    if label:
        result["gt_sha256"] = sha(label)
        result["metrics"] = score(scan.reference(label, cfg.label_id), stages, masks)
    write(out/"case.json", result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ct", nargs="+", required=True, type=Path, help="CT .nii or .nii.gz files")
    ap.add_argument("--gt", nargs="+", type=Path, help="Optional labels, same order as --ct")
    ap.add_argument("--config", required=True, type=Path, help="Detector preprocessing and thresholds JSON")
    ap.add_argument("--weights", required=True, type=Path, help="Trusted Ultralytics detection checkpoint")
    ap.add_argument("--class-id", type=int, help="Override the target class in the profile")
    ap.add_argument("--sam", type=Path, help="SAM ViT-B state_dict. Omit for detection only.")
    ap.add_argument("--point", type=Path, help="Optional PointUNet state_dict for additional prompts")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0")
    ap.add_argument("--assume-mm", action="store_true", help="Treat unknown NIfTI spatial units as mm")
    ap.add_argument("--no-mesh", action="store_true")
    ap.add_argument("--out", required=True, type=Path, help="New directory outside the repository")
    args = ap.parse_args()
    if args.gt and len(args.gt) != len(args.ct):
        ap.error("Supply exactly one reference for each CT")
    if args.point and not args.sam:
        ap.error("--point requires --sam")
    out = args.out.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]) or out.exists() or args.out.is_symlink():
        ap.error("Choose a new output directory outside the repository")
    files = {"yolo": args.weights, "sam": args.sam, "point": args.point}
    for p in [*args.ct, *(args.gt or []), args.config, *files.values()]:
        if p and not p.is_file():
            ap.error(f"Missing input {p}")
    if len(set(p.resolve() for p in args.ct)) != len(args.ct):
        ap.error("Duplicate CT path")
    profile = json.loads(args.config.read_bytes())
    if args.class_id is not None:
        profile["class_id"] = args.class_id
    cfg = Profile(**profile)
    out.mkdir(parents=True, exist_ok=False)
    cache = out/".cache"
    (cache/"Ultralytics").mkdir(parents=True)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(cache),
                      MPLCONFIGDIR=str(cache/"matplotlib"))
    detector = UltralyticsDetector(args.weights, cfg, args.device)
    segmenter = None
    if args.sam:
        from .segment import Segmenter
        segmenter = Segmenter(args.sam, args.point, args.device)
    info = dict(profile=asdict(cfg), class_name=detector.target, device=args.device,
                assume_mm=args.assume_mm, mesh=bool(args.sam and not args.no_mesh),
                versions={m: str(sys.modules[m].__version__) for m in
                          ("ultralytics", "numpy", "torch", "nibabel", "cv2")},
                weights={k: sha(p) for k, p in files.items() if p})
    write(out/"run.json", info)
    summaries = []
    for i, ct in enumerate(args.ct):
        folder = out/f"volume_{i+1:03d}"
        result = run_case(ct, args.gt[i] if args.gt else None, folder, cfg, detector,
                          segmenter, args.assume_mm, not args.no_mesh)
        summaries.append(result)
        print(folder.name, detector.target, result["boxes"], flush=True)
    combined = dict(volumes=len(summaries), cases=summaries)
    if args.gt:
        combined["metrics"] = aggregate([r["metrics"] for r in summaries])
    write(out/"summary.json", combined)
    print("Completed", out)


if __name__ == "__main__":
    main()
