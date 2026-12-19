"""Fine-tune the upstream Yap ONNX recognizer on labeled, cropped text images."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
from onnx2torch import convert
from torch import nn
from torch.utils.data import DataLoader, Dataset

HEIGHT, WIDTH = 32, 384


def load_dictionary(path):
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    words = [raw[str(i)] for i in range(len(raw))]
    if words[0] != '|' or len(set(words)) != len(words):
        raise ValueError('Yap dictionary must have a unique CTC blank at index 0')
    return words


def load_model(path, trainable=False):
    model = convert(onnx.load(str(path)))
    # The exporter stored linear weights used by MatMul as graph initializers.
    # onnx2torch represents these seven matrices as buffers, so expose them
    # to the optimizer while leaving positional encodings and constants intact.
    if trainable:
        promoted = []
        for name, value in list(model.initializers.named_buffers()):
            if value.is_floating_point() and value.ndim == 2 and value.numel() > 10000:
                delattr(model.initializers, name)
                model.initializers.register_parameter(name, nn.Parameter(value.clone()))
                promoted.append(name)
        if len(promoted) != 7:
            raise ValueError(f'Expected seven trainable linear matrices, found {len(promoted)}')
    return model


def verify(model_path, dictionary_path):
    words = load_dictionary(dictionary_path)
    model = load_model(model_path).eval()
    session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    for batch in (1, 4):
        x = np.random.default_rng(batch).random((batch, 1, HEIGHT, WIDTH), dtype=np.float32)
        expected = session.run(None, {session.get_inputs()[0].name: x})[0]
        with torch.no_grad():
            actual = model(torch.from_numpy(x)).cpu().numpy()
        if actual.shape != (24, batch, len(words)):
            raise ValueError(f'Unexpected output shape {actual.shape}')
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
        print(f'batch={batch} shape={actual.shape} max_abs_diff={np.max(np.abs(actual-expected)):.8g}')


class Crops(Dataset):
    def __init__(self, labels, image_dir, words):
        self.root = Path(image_dir)
        self.ids = {word: i for i, word in enumerate(words)}
        self.rows = []
        skipped = 0
        for line in Path(labels).read_text(encoding='utf-8-sig').splitlines():
            path, text = line.split('\t', 1)
            # Preserve the upstream vocabulary and avoid silent CTC truncation.
            if not text or len(text) > 8 or any(c not in self.ids or self.ids[c] == 0 for c in text):
                skipped += 1
                continue
            image = self.root / path
            if not image.is_file():
                raise FileNotFoundError(image)
            self.rows.append((image, text))
        if not self.rows:
            raise ValueError(f'No supported samples in {labels}')
        print(f'{labels}: {len(self.rows)} usable, {skipped} unsupported/overlength')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, text = self.rows[index]
        with Image.open(path) as source:
            image = source.convert('L')
            width = max(1, round(image.width * HEIGHT / image.height))
            if width > WIDTH:
                raise ValueError(f'Crop exceeds model width at height 32: {path}')
            image = image.resize((width, HEIGHT), Image.Resampling.BILINEAR)
            canvas = Image.new('L', (WIDTH, HEIGHT), 0)
            canvas.paste(image, (0, 0))
        x = torch.from_numpy(np.asarray(canvas, dtype=np.float32).copy() / 255.0).unsqueeze(0)
        return x, text


def decode(output, words):
    sequences = output.argmax(dim=-1).transpose(0, 1).cpu().tolist()
    result = []
    for seq in sequences:
        previous = None
        chars = []
        for value in seq:
            if value != 0 and value != previous:
                chars.append(words[value])
            previous = value
        result.append(''.join(chars))
    return result


def train(args):
    words = load_dictionary(args.dictionary)
    train_set = Crops(args.train_labels, args.image_dir, words)
    val_set = Crops(args.val_labels, args.image_dir, words)
    overlap = {text for _, text in train_set.rows} & {text for _, text in val_set.rows}
    if overlap:
        raise ValueError(f'Train and validation share {len(overlap)} distinct text labels')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; install a CUDA-enabled PyTorch build')
    torch.manual_seed(args.seed)
    model = load_model(args.model, trainable=True).to('cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=0)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        for step, (images, texts) in enumerate(train_loader, 1):
            images = images.to('cuda')
            targets = torch.tensor([train_set.ids[c] for text in texts for c in text], dtype=torch.long, device='cuda')
            lengths = torch.tensor([len(text) for text in texts], dtype=torch.long, device='cuda')
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            input_lengths = torch.full((len(texts),), logits.shape[0], dtype=torch.long, device='cuda')
            loss = loss_fn(logits, targets, input_lengths, lengths)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite CTC loss')
            loss.backward()
            optimizer.step()
            if step % 50 == 0:
                print(f'epoch={epoch+1} step={step}/{len(train_loader)} loss={loss.item():.5f}', flush=True)
        model.eval()
        exact = 0
        with torch.no_grad():
            for images, texts in val_loader:
                predictions = decode(model(images.to('cuda')), words)
                exact += sum(a == b for a, b in zip(predictions, texts))
        accuracy = exact / len(val_set)
        print(f'epoch={epoch+1} val_exact={exact}/{len(val_set)} ({accuracy:.4%})', flush=True)
        torch.save(model.state_dict(), out / 'latest.pt')
        if accuracy > best:
            best = accuracy
            torch.save(model.state_dict(), out / 'best.pt')


def export(args):
    words = load_dictionary(args.dictionary)
    model = load_model(args.model, trainable=True)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    x = torch.rand(1, 1, HEIGHT, WIDTH)
    torch.onnx.export(model, x, args.output, input_names=['input'], output_names=['output'],
                      dynamic_axes={'input': {0: 'image_num'}, 'output': {1: 'image_num'}},
                      opset_version=11, dynamo=False)
    onnx.checker.check_model(onnx.load(args.output))
    session = ort.InferenceSession(str(args.output), providers=['CPUExecutionProvider'])
    for batch in (1, 4, 5):
        sample = torch.rand(batch, 1, HEIGHT, WIDTH)
        with torch.no_grad():
            expected = model(sample).numpy()
        actual = session.run(None, {session.get_inputs()[0].name: sample.numpy()})[0]
        if actual.shape != (24, batch, len(words)):
            raise ValueError(f'Invalid output shape {actual.shape}')
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    print(f'Export verified for batches 1, 4, and 5: {args.output}')


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('verify', 'train', 'export'):
        p = sub.add_parser(name)
        p.add_argument('--model', required=True)
        p.add_argument('--dictionary', required=True)
        if name == 'train':
            p.add_argument('--image-dir', required=True)
            p.add_argument('--train-labels', required=True)
            p.add_argument('--val-labels', required=True)
            p.add_argument('--output', required=True)
            p.add_argument('--epochs', type=int, default=3)
            p.add_argument('--batch-size', type=int, default=16)
            p.add_argument('--lr', type=float, default=0.00001)
            p.add_argument('--seed', type=int, default=42)
        if name == 'export':
            p.add_argument('--checkpoint', required=True)
            p.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        verify(args.model, args.dictionary)
    elif args.command == 'train':
        train(args)
    else:
        export(args)


if __name__ == '__main__':
    main()
