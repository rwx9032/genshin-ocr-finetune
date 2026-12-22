"""Reconstruct the native 48-step Yap recognizer from the published graph and state dict."""
from pathlib import Path
import onnx
import torch
from torch import nn
from onnx2torch import convert


def load_model(directory=None):
    directory = Path(directory) if directory is not None else Path(__file__).resolve().parent
    model = convert(onnx.load(str(directory / "training_graph.onnx")))
    promoted = []
    for name, value in list(model.initializers.named_buffers()):
        if value.is_floating_point() and value.ndim == 2 and value.numel() > 10000:
            delattr(model.initializers, name)
            model.initializers.register_parameter(name, nn.Parameter(value.clone()))
            promoted.append(name)
    if len(promoted) != 7:
        raise ValueError(f"Expected 7 trainable matrix initializers, got {len(promoted)}")
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()
