"""Test cho tools/matte_bench.py (khong GPU)."""
import importlib.util
from pathlib import Path

import numpy as np

_PATH = Path(__file__).resolve().parents[1] / "tools" / "matte_bench.py"
_spec = importlib.util.spec_from_file_location("matte_bench", _PATH)
mb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mb)


def _rect(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), np.float32)
    m[y0:y1, x0:x1] = 1
    return m


def test_make_bg_shapes():
    for kind in mb.DEFAULT_BGS:
        img = mb.make_bg(kind, 64, 80, t=3)
        assert img.shape == (64, 80, 3)
        assert img.dtype == np.uint8


def test_identical_rect_metrics():
    g = _rect(120, 120, 30, 90, 30, 90)
    m = mb.frame_metrics(g, g)
    assert m["iou"] == 1
    assert m["sad_k"] == 0
    assert m["gap_leak"] in (None, 0.0)  # solid rect: vung khe rong -> None


def test_gap_leak():
    gt = np.zeros((200, 200), np.float32)
    gt[50:100, 50:100] = 1
    gt[50:100, 103:153] = 1  # khe 3px
    pred = gt.copy()
    pred[50:100, 100:103] = 1  # lap khe
    assert mb.frame_metrics(pred, gt)["gap_leak"] > 0
    assert mb.frame_metrics(gt, gt)["gap_leak"] == 0


def test_dtssd():
    g = _rect(60, 60, 10, 40, 10, 40)
    same = [g.copy() for _ in range(5)]
    assert mb.dtssd(same, same) == 0
    flicker = [np.zeros_like(g) if t % 2 else np.ones_like(g) for t in range(5)]
    static = [g.copy() for _ in range(5)]
    assert mb.dtssd(flicker, static) > 0


def test_bf_identical():
    g = _rect(120, 120, 30, 90, 30, 90)
    assert mb.bf_score(g, g) == 1.0
