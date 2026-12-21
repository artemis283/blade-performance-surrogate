"""1D-CNN models after Forrester et al. (GT2026), Sec. 5 / Fig. 6 (PyTorch).

GeometryEncoder (Fig. 6, top): Conv1d(kernel 3, stride 2) blocks with channels
32 -> 64 -> 128 -> 256 -> 512 -> 1024 over the "3D spiral" sequence (x/y/z as
3 input channels), then a 1024-d vector and a fully connected layer to a
128-d embedding.

Not specified in the paper, our choices (configurable):
  * how the (1024 x L/64) conv output becomes the 1024-d vector: global average
    pooling (flattening would need ~0.5 billion weights at L = 30,100);
  * activation LeakyReLU(0.2) and BatchNorm after each conv (as in the BezierGAN
    discriminator the paper cites as inspiration);
  * padding 1, so each layer halves the length (30,100 -> 15,050, as in Fig. 6).

CNNBase: encoder + MLP head on [embedding, Omega, P] -> 3 standardised scalars.
CLIPModel: encoder + physics encoder (one linear layer, field -> 128) trained
with the symmetric InfoNCE loss of Radford et al. (2021), learnable temperature.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeometryEncoder(nn.Module):
    def __init__(self, in_channels=3, channels=(32, 64, 128, 256, 512, 1024), kernel=3, stride=2,
                 fc_hidden=1024, embed_dim=128, batchnorm=True, negative_slope=0.2, pooling="mean"):
        super().__init__()
        layers, c_in = [], in_channels
        for c in channels:
            layers.append(nn.Conv1d(c_in, c, kernel, stride=stride, padding=kernel // 2, bias=not batchnorm))
            if batchnorm:
                layers.append(nn.BatchNorm1d(c))
            layers.append(nn.LeakyReLU(negative_slope))
            c_in = c
        self.conv = nn.Sequential(*layers)
        self.pooling = pooling
        fc = []
        if fc_hidden:
            fc += [nn.Linear(c_in, fc_hidden), nn.LeakyReLU(negative_slope)]
            c_in = fc_hidden
        fc.append(nn.Linear(c_in, embed_dim))
        self.fc = nn.Sequential(*fc)
        self.embed_dim = embed_dim

    def forward(self, x):
        """x: (batch, L, 3) -> (batch, embed_dim)."""
        h = self.conv(x.transpose(1, 2))  # (B, C, L')
        h = h.mean(dim=2) if self.pooling == "mean" else h.amax(dim=2)
        return self.fc(h)


class MLPHead(nn.Module):
    def __init__(self, d_in, d_out=3, hidden=(256, 256), negative_slope=0.2, dropout=0.0):
        super().__init__()
        layers = []
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.LeakyReLU(negative_slope)]
            if dropout:
                layers.append(nn.Dropout(dropout))
            d_in = h
        layers.append(nn.Linear(d_in, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNNBase(nn.Module):
    """Paper's baseline: geometry encoder + prediction head, trained end to end (MSE)."""

    def __init__(self, encoder: GeometryEncoder, n_extra=2, n_out=3, head_hidden=(256, 256), dropout=0.0):
        super().__init__()
        self.encoder = encoder
        self.head = MLPHead(encoder.embed_dim + n_extra, n_out, head_hidden, dropout=dropout)

    def forward(self, geom, extra):
        return self.head(torch.cat([self.encoder(geom), extra], dim=1))


class CLIPModel(nn.Module):
    """Geometry encoder + linear physics encoder in a shared embedding space."""

    def __init__(self, encoder: GeometryEncoder, physics_dim: int, init_temperature=0.07):
        super().__init__()
        self.encoder = encoder
        self.physics = nn.Linear(physics_dim, encoder.embed_dim)
        # logit scale = 1 / temperature, learned in log space (as in CLIP)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))

    def forward(self, geom, phys):
        g = F.normalize(self.encoder(geom), dim=-1)
        p = F.normalize(self.physics(phys), dim=-1)
        return g, p

    def loss(self, geom, phys):
        g, p = self(geom, phys)
        scale = self.logit_scale.clamp(max=math.log(100.0)).exp()  # CLIP clips the scale at 100
        return clip_loss(g, p, scale)


def clip_loss(g: torch.Tensor, p: torch.Tensor, logit_scale) -> torch.Tensor:
    """Symmetric InfoNCE: blade i's geometry should match blade i's physics and vice versa.

    g, p: L2-normalised embeddings (batch, d).
    """
    logits = logit_scale * g @ p.t()
    target = torch.arange(len(g), device=g.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def build_encoder(cfg: dict) -> GeometryEncoder:
    return GeometryEncoder(
        channels=tuple(cfg.get("channels", (32, 64, 128, 256, 512, 1024))),
        kernel=cfg.get("kernel", 3), stride=cfg.get("stride", 2), fc_hidden=cfg.get("fc_hidden", 1024),
        embed_dim=cfg.get("embed_dim", 128), batchnorm=cfg.get("batchnorm", True),
        negative_slope=cfg.get("negative_slope", 0.2), pooling=cfg.get("pooling", "mean"),
    )
