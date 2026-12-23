"""Command-line entry points for the LDCNet three-seed experiments."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUNS = BASE / "FullSeedRuns"
CODE = RUNS / "code"
SIDES = {"DRIVE": 608, "STARE": 704, "CHASE_DB1": 1024, "HRF": 1344}
FAST = Path("models/FastSAM/weights/FastSAM-s.pt")
DIGEST = "e9034d7478a8e9d1bfb57b51592e521a253287c7cdcf79258f61ea6d68584a0d"


def check_file(path, expected):
    if not path.is_file():
        raise SystemExit(f"Missing file: {path}. See README.md for the input layout.")
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch: {path}")


def data_check(root, dataset, splits):
    with (BASE / "images.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    count = 0
    for split in splits:
        samples = [r for r in rows if r["dataset"] == dataset and r["partition"] == split]
        if not samples:
            raise SystemExit(f"No manifest entries for {dataset}/{split}")
        for folder, col in [("input", "input"), ("label", "mask")]:
            directory = root / "dataset" / dataset / split / folder
            for row in samples:
                check_file(directory / row[col], row["sha256_" + col])
            extra = {p.name for p in directory.iterdir() if not p.name.startswith(".")} - {
                r[col] for r in samples
            }
            if extra:
                raise SystemExit(f"Unexpected files in {directory}: {sorted(extra)[:5]}")
        count += len(samples)
    print(f"{dataset}: checked {count} image/mask pairs.", flush=True)


def load_model(args):
    import torch
    from ldcnet import FundusVesselSeg
    from portable import Mamba

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Use --device cpu.")
    if args.weights:
        task = args.weights
    else:
        task = RUNS / "records" / args.dataset / str(args.seed) / "best.pt"
        with (RUNS / "checkpoints.csv").open() as f:
            row = next(
                r
                for r in csv.DictReader(f)
                if r["dataset"] == args.dataset and int(r["seed"]) == args.seed
            )
        check_file(task, row["best_sha256"])
    net = FundusVesselSeg(str(args.root / FAST), device=args.device)
    net.load_state_dict(torch.load(task, map_location="cpu", weights_only=True), strict=True)
    net.to(device=args.device, memory_format=torch.channels_last).eval()
    net.fastsam_encoder.model.model.to(memory_format=torch.channels_last).eval()
    if args.device.startswith("cuda"):
        try:
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        except (ImportError, RuntimeError, OSError):
            print("Using the PyTorch reference scan.")
        else:
            for layer in net.modules():
                if isinstance(layer, Mamba):
                    layer.cuda_scan = selective_scan_fn
    print(f"Task weights: {task}", flush=True)
    return net


def run(args):
    import numpy as np
    from PIL import Image
    from common import pad, predict

    net = load_model(args)
    side = SIDES[args.dataset]

    def forward(image):
        if max(image.size) > side:
            raise SystemExit(
                f"Image {image.size} exceeds the {side}-pixel canvas. Prepare it at the dataset resolution."
            )
        square, rect = pad(image, side)
        prob = predict(net, square)[rect].copy()
        if not np.isfinite(prob).all() or prob.shape != (image.height, image.width):
            raise RuntimeError("Invalid output map.")
        return prob

    if args.command == "predict":
        with Image.open(args.image) as im:
            prob = forward(im.convert("RGB"))
        mask = (prob > 0.5).astype(np.uint8) * 255
        np.save(args.out / "probability.npy", prob)
        Image.fromarray(mask).save(args.out / "mask.png")
        print(f"Saved {mask.shape[1]} x {mask.shape[0]} prediction in {args.out}")
        return

    from sklearn.metrics import roc_auc_score
    from common import pairs

    records = []
    for name, im, y in pairs(args.dataset):
        p = forward(im)
        b = p > 0.5
        tp, tn, fp, fn = [int(x.sum()) for x in (b & y, ~b & ~y, b & ~y, ~b & y)]
        records.append(
            dict(
                image=name,
                tp=tp,
                tn=tn,
                fp=fp,
                fn=fn,
                auc=float(roc_auc_score(y.ravel(), p.ravel())),
            )
        )
        print(name, flush=True)
    t, n, f, m = [float(sum(r[k] for r in records)) for k in ("tp", "tn", "fp", "fn")]
    denom = np.sqrt((t + f) * (t + m) * (n + f) * (n + m))
    scores = dict(
        mIoU=50 * (t / (t + f + m) + n / (n + f + m)),
        F1=200 * t / (2 * t + f + m),
        Acc=100 * (t + n) / (t + n + f + m),
        AUC=100 * float(np.mean([r["auc"] for r in records])),
        Sen=100 * t / (t + m),
        MCC=100 * (t * n - f * m) / denom if denom else 0.0,
    )
    for stem, values in [("per_image", records), ("metrics_percent", scores)]:
        (args.out / (stem + ".json")).write_text(
            json.dumps(values, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(scores, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "train", "predict", "evaluate"):
        sub = subs.add_parser(name)
        sub.add_argument(
            "--root",
            type=Path,
            default=Path(os.getenv("LDC_ROOT", BASE)),
            help="Directory containing dataset/ and models/",
        )
        sub.add_argument("--dataset", choices=SIDES, required=name != "check")
        if name == "check":
            continue
        sub.add_argument("--seed", type=int, choices=[17, 29, 43], default=17)
        sub.add_argument("--device", default="cpu", help="cpu or cuda:0")
        if name == "train":
            sub.add_argument(
                "--smoke",
                action="store_true",
                help="One two-view batch, without saving a checkpoint",
            )
        else:
            sub.add_argument(
                "--weights", type=Path, help="Custom task state dict in place of the archived seed"
            )
            sub.add_argument(
                "--out", type=Path, required=True, help="New or empty output directory"
            )
            if name == "predict":
                sub.add_argument("--image", required=True, type=Path)

    args = parser.parse_args()
    args.root = args.root.resolve()
    check_file(args.root / FAST, DIGEST)
    if args.command == "check":
        for d in [args.dataset] if args.dataset else SIDES:
            data_check(args.root, d, ["train", "val"])
        return
    os.environ.update(
        LDC_ROOT=str(args.root), LDC_DEVICE=args.device, PYTHONHASHSEED=str(args.seed)
    )
    if args.command == "train":
        data_check(args.root, args.dataset, ["train", "val"])
        subprocess.run(
            [sys.executable, str(CODE / "fit_seed.py"), args.dataset, str(args.seed)]
            + (["--smoke"] if args.smoke else []),
            cwd=BASE,
            check=True,
        )
        return
    if args.command == "evaluate":
        data_check(args.root, args.dataset, ["val"])
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Choose a new or empty --out directory.")
    args.out.mkdir(exist_ok=True, parents=True)
    os.environ["LDC_OUT"] = str(args.out)
    sys.path.insert(0, str(CODE))
    run(args)


if __name__ == "__main__":
    main()
