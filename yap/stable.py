"""Fine-tune and deploy the published 48-step adaptive Yap model."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import requests
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from finetune import decode, load_dictionary, text_template
from load_adaptive import features, load_adaptive

MANIFEST = json.loads(Path(__file__).with_name("stable.json").read_text())
COMPONENTS = ("low", "presence", "screen", "verifier")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(root):
    root.mkdir(parents=True, exist_ok=True)
    base = "https://huggingface.co/rwx9032/Genshin-Yap-48-step/resolve/"
    for name, expected in MANIFEST["sha256"].items():
        path = root / name
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"Different local file: {path}. Choose another directory.")
            continue
        url = base + MANIFEST["revision"] + "/" + name
        response = requests.get(url, timeout=(15, 180))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")
        path.write_bytes(response.content)
        print("Verified", name)


class Samples(Dataset):
    def __init__(self, path, words):
        self.rows = []
        alphabet = set(words[1:])
        for n, row in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            parts = row.split("\t")
            if len(parts) != 3:
                raise ValueError(f"{path}:{n}: expected path, text, group")
            rel, text, group = parts
            if (group not in ("normal", "weak", "extreme", "blank")
                    or (not text) != (group == "blank")
                    or len(text) > 8 or set(text) - alphabet):
                raise ValueError(f"{path}:{n}: invalid group or unsupported label")
            self.rows.append((path.parent / rel, text, group))
        if not self.rows:
            raise ValueError(f"Empty dataset: {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, text, group = self.rows[index]
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        if image.dtype != np.uint8:
            raise ValueError(f"Expected 8-bit crop: {path}")
        if image.shape[:2] == (32, 384):
            image = image[:, :221]
        else:
            image = cv2.resize(image, (221, 32), interpolation=cv2.INTER_LINEAR)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        x = np.pad(image, ((0, 0), (0, 163))).astype(np.float32) / 255
        return torch.from_numpy(x[None]), text, group


def objective(model, stage, batch, ids, words, device):
    images, texts, groups = batch
    x = images.to(device)
    if stage in ("low", "clear"):
        y = getattr(model, stage)(x)
        lengths = torch.tensor([len(t) for t in texts], dtype=torch.long)
        target = torch.tensor([ids[c] for t in texts for c in t],
                              dtype=torch.long, device=device)
        return F.ctc_loss(y, target, torch.full_like(lengths, 48), lengths)
    if stage == "presence":
        logits = model.presence(x[:, :, :, :96])
        labels = [bool(t) for t in texts]
    elif stage == "screen":
        logits = model.screen(x[:, :, :, :192])
        labels = [g == "normal" for g in groups]
    else:
        with torch.no_grad():
            p = model.probabilities(x)
            labels = [a == b for a, b in zip(decode(p, words), texts)]
        logits = model.verifier(features(p))
    return F.binary_cross_entropy_with_logits(
        logits.flatten(), torch.tensor(labels, device=device, dtype=torch.float32))


def save(model, src, out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ("training_graph.onnx", "index_2_word.json"):
        shutil.copyfile(src / name, out / name)
    torch.save(model.clear.state_dict(), out / "model.pt")
    torch.save({k: getattr(model, k).state_dict() for k in COMPONENTS},
               out / "fade_components.pt")


def train(args, words):
    train_set = Samples(args.train, words)
    val_set = Samples(args.val, words)
    def keys(ds):
        return {text_template(t) for _, t, _ in ds.rows if t}
    if keys(train_set) & keys(val_set):
        raise ValueError("Train and validation share normalized text templates")
    if {p.resolve() for p, _, _ in train_set.rows} & {p.resolve() for p, _, _ in val_set.rows}:
        raise ValueError("Train and validation share an image")
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Choose a new checkpoint directory")
    for ds in (train_set, val_set):
        groups = {g for _, _, g in ds.rows}
        if args.stage == "presence" and ("blank" not in groups or len(groups) < 2):
            raise ValueError("Presence training needs blank and text crops")
        if args.stage == "screen" and ("normal" not in groups or not groups & {"weak", "extreme"}):
            raise ValueError("Screen training needs normal and faded crops")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = load_adaptive(args.model).to(device).eval().requires_grad_(False)
    branch = getattr(model, args.stage).requires_grad_(True)
    ids = {c: i for i, c in enumerate(words)}
    optimizer = torch.optim.AdamW(branch.parameters(), lr=args.lr)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        for training, dataset in ((True, train_set), (False, val_set)):
            branch.train(training)
            total = 0.
            for batch in DataLoader(dataset, batch_size=args.batch, shuffle=training):
                with torch.set_grad_enabled(training):
                    loss = objective(model, args.stage, batch, ids, words, device)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(branch.parameters(), 5.)
                    optimizer.step()
                total += loss.item() * len(batch[1])
            mean = total / len(dataset)
            print(epoch, "train" if training else "validation", mean, flush=True)
        if mean < best:
            best = mean
            save(model, args.model, args.out)
            (args.out / "selection.json").write_text(json.dumps(
                {"epoch": epoch, "stage": args.stage, "validation_loss": best}))


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def verify(model, path):
    sess = session(path)
    torch.manual_seed(48)
    for n in (1, 4, 5):
        x = torch.rand(n, 1, 32, 384) * torch.linspace(.02, 1, n).view(n, 1, 1, 1)
        x[:, :, :, 221:] = 0
        expected = model(x).numpy()
        actual = sess.run(None, {"input": x.numpy()})[0]
        if actual.shape != (48, n, 2201):
            raise ValueError(actual.shape)
        np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=3e-4)
        print("Verified", actual.shape)


def export(root, out):
    if root.resolve() == out.resolve():
        raise ValueError("Keep deployment files separate from training weights")
    out.mkdir(parents=True, exist_ok=True)
    model = load_adaptive(root)
    path = out / "model_training.onnx"
    temp = out / "candidate.onnx"
    torch.onnx.export(model, torch.rand(1, 1, 32, 384), str(temp),
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {1: "batch"}},
                      opset_version=13, dynamo=False)
    graph = onnx.shape_inference.infer_shapes(onnx.load(temp), data_prop=True)
    if any(node.op_type == "If" for node in graph.graph.node):
        raise ValueError("Conditional graphs are unsafe for alternating OpenVINO inputs")
    onnx.checker.check_model(graph)
    onnx.save(graph, temp)
    verify(model, temp)
    temp.replace(path)
    shutil.copyfile(root / "index_2_word.json", out / "index_2_word.json")


def evaluate(root, labels, words, batch_size):
    sess = session(root / "model_training.onnx")
    report = {}
    for x, texts, groups in DataLoader(Samples(labels, words), batch_size=batch_size):
        result = sess.run(None, {"input": x.numpy()})[0]
        for group, gt, pred in zip(groups, texts, decode(torch.from_numpy(result), words)):
            row = report.setdefault(group, dict(count=0, outputs=0, wrong=0, exact=0))
            row["count"] += 1
            row["outputs"] += int(bool(pred))
            row["wrong"] += int(bool(pred) and gt != pred)
            row["exact"] += int(gt == pred)
    for row in report.values():
        n = row["outputs"]
        row["coverage"] = n / row["count"]
        row["precision"] = (n - row["wrong"]) / n if n else None
        row["exact_rate"] = row["exact"] / row["count"]
    print(json.dumps(report, indent=2))


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("download", "verify", "train", "export", "evaluate"):
        cmd = subs.add_parser(name)
        cmd.add_argument("--model", type=Path, default=Path("pretrained/stable"))
        if name in ("export", "train"):
            cmd.add_argument("--out", required=True, type=Path)
        if name in ("evaluate", "train"):
            cmd.add_argument("--batch", type=int, default=32)
        if name == "evaluate":
            cmd.add_argument("--labels", required=True, type=Path)
        if name == "train":
            cmd.add_argument("--stage", required=True, choices=("clear", *COMPONENTS))
            cmd.add_argument("--train", required=True, type=Path)
            cmd.add_argument("--val", required=True, type=Path)
            cmd.add_argument("--epochs", type=int, default=3)
            cmd.add_argument("--lr", type=float, default=2e-5)
            cmd.add_argument("--seed", type=int, default=48)
            cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.action == "download":
        return download(args.model)
    dictionary = args.model / "index_2_word.json"
    if digest(dictionary) != MANIFEST["sha256"][dictionary.name]:
        raise ValueError("Expected the published 2201-class dictionary")
    words = load_dictionary(dictionary)
    if args.action == "train":
        if args.epochs < 1 or args.lr <= 0:
            parser.error("epochs and lr must be positive")
        train(args, words)
    elif args.action == "export":
        export(args.model, args.out)
    elif args.action == "verify":
        verify(load_adaptive(args.model), args.model / "model_training.onnx")
    else:
        evaluate(args.model, args.labels, words, args.batch)


if __name__ == "__main__":
    main()
