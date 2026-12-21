import math

import numpy as np
import pytest
import torch

from src.data.aerofoil import GlobalStandardizer, PerBladeMinMax, field_spiral, resample_grid, spiral
from src.models.cnn1d import CLIPModel, CNNBase, GeometryEncoder, clip_loss
from src.train.cnn1d import Prepared, SVRHead, embed, predict_cnn_base, train_clip, train_cnn_base

TINY = dict(channels=(4, 8, 16), fc_hidden=16, embed_dim=8)


def test_encoder_halves_length_like_fig6():
    enc = GeometryEncoder()  # paper sizes
    lengths, L = [], 30100
    for m in enc.conv:
        if isinstance(m, torch.nn.Conv1d):
            L = (L + 2 * m.padding[0] - m.kernel_size[0]) // m.stride[0] + 1
            lengths.append(L)
    assert lengths[:2] == [15050, 7525]  # Fig. 6: 30100 -> 15050 -> 7525 -> ...
    assert lengths[-1] == 471  # Fig. 6 labels 470 (and 3672 for 3763: labels are approximate)
    assert enc(torch.randn(2, 15984, 3)).shape == (2, 128)


def test_cnn_base_and_clip_shapes():
    enc = GeometryEncoder(**TINY)
    g = torch.randn(5, 100, 3)
    assert CNNBase(enc, head_hidden=(16,))(g, torch.randn(5, 2)).shape == (5, 3)
    clip = CLIPModel(GeometryEncoder(**TINY), physics_dim=100)
    ge, pe = clip(g, torch.randn(5, 100))
    assert ge.shape == pe.shape == (5, 8)
    assert torch.allclose(ge.norm(dim=1), torch.ones(5))
    loss = clip.loss(g, torch.randn(5, 100))
    loss.backward()
    assert torch.isfinite(loss) and clip.logit_scale.grad is not None


def test_clip_loss_hand_example():
    g = torch.eye(2)
    # logits [[1,0],[0,1]]: CE per row = log(1 + e^-1), both directions identical
    assert clip_loss(g, g, 1.0).item() == pytest.approx(math.log(1 + math.exp(-1)))
    # matched pairs at a high scale -> ~0; swapped pairs -> large
    assert clip_loss(g, g, 100.0).item() < 1e-6
    assert clip_loss(g, g.flip(0), 100.0).item() > 50


def test_spiral_is_ring_by_ring_and_resample_identity():
    ogrid = np.arange(6 * 4).reshape(6, 4)  # 6 rings x 4 around
    pts = np.random.default_rng(0).normal(size=(2, 24, 3))
    s = spiral(pts, ogrid, rings=(1, 4))
    assert s.shape == (2, 12, 3)
    assert np.array_equal(s[0, :4], pts[0, ogrid[1]]) and np.array_equal(s[0, 4:8], pts[0, ogrid[2]])
    grid = pts[:, ogrid[1:4]]
    assert np.allclose(resample_grid(grid, (3, 4)), grid)
    up = resample_grid(grid, (5, 8))
    assert up.shape == (2, 5, 8, 3)
    assert np.allclose(up[:, 0, 0], grid[:, 0, 0]) and np.allclose(up[:, -1, 0], grid[:, -1, 0])
    assert np.allclose(up[:, 0, 7], 0.5 * (grid[:, 0, 3] + grid[:, 0, 0]))  # periodic around the blade
    assert field_spiral(pts[..., 0], ogrid, rings=(1, 4)).shape == (2, 12)


def test_coordinate_scalers():
    X = np.random.default_rng(1).normal(size=(3, 50, 3)) * [1, 2, 3] + [5, 0, -1]
    Y = PerBladeMinMax().transform(X)
    assert np.allclose(Y.min(axis=1), -1) and np.allclose(Y.max(axis=1), 1)
    Z = GlobalStandardizer().fit(X).transform(X)
    assert np.allclose(Z.reshape(-1, 3).mean(0), 0, atol=1e-12) and np.allclose(Z.reshape(-1, 3).std(0), 1)


def test_svr_head_fits_quadratic():
    rng = np.random.default_rng(0)
    Z, inp = rng.normal(size=(200, 4)), rng.normal(size=(200, 2))
    y = np.column_stack([Z[:, 0] ** 2 + inp[:, 0], Z[:, 1] * Z[:, 2], inp[:, 1]])
    pred = SVRHead(C=10.0, epsilon=0.01).fit(Z, inp, y).predict(Z, inp)
    assert np.corrcoef(pred[:, 0], y[:, 0])[0, 1] > 0.95


def _fake(n=20, rings=4, around=8, seed=0):
    rng = np.random.default_rng(seed)
    nn_ = rings * around
    return {"ids": np.arange(n), "points": rng.normal(size=(n, nn_, 3)), "inputs": rng.normal(size=(n, 2)),
            "scalars": rng.normal(size=(n, 3)), "Pressure": rng.normal(size=(n, nn_))}


def _cfg(epochs, every=2):
    return {"data": {"rings": [0, 4], "coord_scaling": "global_std"}, "encoder": dict(TINY),
            "head": {"hidden": [16]}, "train": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 8,
                                                "epochs": epochs, "checkpoint_every": every, "early_stopping_patience": 0}}


def test_cnn_base_checkpoint_resume_matches_straight_run(tmp_path):
    ogrid = np.arange(32).reshape(4, 8)
    data = _fake()
    prep = Prepared(_cfg(4), ogrid, data)
    straight = train_cnn_base(_cfg(4), prep, data, None, 0, torch.device("cpu"), tmp_path / "a", fixed_epochs=4, log=lambda *_: None)
    train_cnn_base(_cfg(2), prep, data, None, 0, torch.device("cpu"), tmp_path / "b", fixed_epochs=2, log=lambda *_: None)
    resumed = train_cnn_base(_cfg(4), prep, data, None, 0, torch.device("cpu"), tmp_path / "b", fixed_epochs=4, log=lambda *_: None)
    a = predict_cnn_base(straight["model"], prep, data, torch.device("cpu"))
    b = predict_cnn_base(resumed["model"], prep, data, torch.device("cpu"))
    assert np.allclose(a, b, atol=1e-6)
    assert [h["epoch"] for h in resumed["history"]] == [1, 2, 3, 4]


def test_clip_training_runs_and_embeds(tmp_path):
    ogrid = np.arange(32).reshape(4, 8)
    data = _fake()
    cfg = _cfg(2)
    prep = Prepared(cfg, ogrid, data)
    r = train_clip(cfg, prep, data, 0, torch.device("cpu"), tmp_path, val=data, log=lambda *_: None)
    assert len(r["history"]) == 2 and np.isfinite(r["history"][-1]["train_clip_loss"])
    Z = embed(r["model"].encoder, prep, data, torch.device("cpu"))
    assert Z.shape == (20, 8)
