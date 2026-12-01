"""Classifier heads on top of openWakeWord features (16 frames x 96).

  dnn : the openWakeWord head (flatten -> MLP). Tiny and fast.
  gru : GRU over the 16 frames + attention pooling - the CRNN idea from the speaker client
        (conv -> GRU -> attention), applied to the much better pretrained embedding features.

Both export to ONNX with input [1, 16, 96] -> output [1, 1] (probability), the same contract as
openWakeWord models, so the result also runs in the stock openWakeWord library / device_detect.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from akylai.config import FEATURE_DIM, N_FEATURE_FRAMES


class DNNHead(nn.Module):
    def __init__(self, layer_size: int = 128, n_blocks: int = 2, dropout: float = 0.2):
        super().__init__()
        layers = [nn.Flatten(), nn.Linear(N_FEATURE_FRAMES * FEATURE_DIM, layer_size), nn.LayerNorm(layer_size), nn.ReLU()]
        for _ in range(n_blocks - 1):
            layers += [nn.Dropout(dropout), nn.Linear(layer_size, layer_size), nn.LayerNorm(layer_size), nn.ReLU()]
        layers += [nn.Linear(layer_size, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):                 # logits
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.energy = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, h):
        a = torch.softmax(self.energy(h), dim=1)
        return (h * a).sum(dim=1)


class GRUHead(nn.Module):
    def __init__(self, layer_size: int = 64, n_blocks: int = 2, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(FEATURE_DIM), nn.Linear(FEATURE_DIM, layer_size), nn.ReLU())
        self.gru = nn.GRU(layer_size, layer_size, num_layers=n_blocks, batch_first=True,
                          dropout=dropout if n_blocks > 1 else 0.0)
        self.att = Attention(layer_size)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * layer_size, 1))

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return self.out(torch.cat([self.att(h), h[:, -1]], dim=-1))   # attention summary + last state


HEADS = {"dnn": DNNHead, "gru": GRUHead}


def build(kind: str = "dnn", **kw) -> nn.Module:
    return HEADS[kind](**kw)


class _WithSigmoid(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.sigmoid(self.m(x))


def export_onnx(model: nn.Module, path: Path, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = _WithSigmoid(model.cpu().eval())
    dummy = torch.zeros(1, N_FEATURE_FRAMES, FEATURE_DIM)
    torch.onnx.export(model, dummy, str(path), input_names=["input"], output_names=["output"],
                      opset_version=17, dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                      dynamo=False)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
