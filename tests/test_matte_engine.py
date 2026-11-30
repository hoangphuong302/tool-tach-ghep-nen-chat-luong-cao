import cv2
import numpy as np
import pytest

from src import matte_engine
from src.video_io import load_alpha, save_mask


def _video(tmp_path, masks, brightness=None):
    frames, semantic = [], []
    for index, mask in enumerate(masks):
        frame_path = tmp_path / f"frame-{index}.png"
        mask_path = tmp_path / f"mask-{index}.png"
        value = brightness[index] if brightness is not None else 0
        assert cv2.imwrite(str(frame_path), np.full((*mask.shape, 3), value, dtype=np.uint8))
        save_mask(mask, mask_path)
        frames.append(frame_path)
        semantic.append(mask_path)
    return frames, semantic


def test_trimap_default_and_explicit_band():
    mask = np.zeros((80, 120), dtype=np.uint8)
    mask[20:60, 30:90] = 255
    trimap = matte_engine.build_trimap(mask)

    assert set(np.unique(trimap)) == {0, 128, 255}
    assert trimap[40, 23:31].tolist() == [0, 128, 128, 128, 128, 128, 128, 128]
    assert trimap[40, 35:37].tolist() == [128, 255]
    assert matte_engine.build_trimap(mask, band_px=2)[40, 27:33].tolist() == [0, 128, 128, 128, 128, 255]

    bigger = np.pad(mask, ((960, 960), (0, 0)))
    scaled = matte_engine.build_trimap(bigger)
    assert scaled[1000, 17:19].tolist() == [0, 128]


def test_guided_matte_preserves_background_gap(tmp_path):
    mask = np.zeros((64, 96), dtype=np.uint8)
    mask[12:54, 8:32] = 1
    mask[12:54, 64:88] = 1
    frames, semantic = _video(tmp_path, [mask, mask])

    def fills_everything(index, frame, seed):
        return np.full_like(mask, 0.87, dtype=np.float32)

    paths = matte_engine.guided_video_matte(frames, semantic, {0: mask}, tmp_path / "out", matte_fn=fills_everything)
    for path in paths:
        alpha = load_alpha(path)
        assert alpha[30, 18] == 1
        assert alpha[30, 48] == 0
        assert alpha[2, 2] == 0
        assert 0.85 < alpha[30, 34] < 0.89


@pytest.mark.parametrize("width", [6, 8, 12, 16, 20])
@pytest.mark.parametrize("touches_frame", [True, False])
def test_guided_matte_rejects_opaque_fill_in_narrow_channel(tmp_path, width, touches_frame):
    mask = np.zeros((80, 100), dtype=np.uint8)
    rows = slice(None) if touches_frame else slice(10, 58)
    mask[rows, 10:40] = 1
    mask[rows, 40 + width:70 + width] = 1
    frames, semantic = _video(tmp_path, [mask])

    paths = matte_engine.guided_video_matte(
        frames, semantic, {0: mask}, tmp_path / "out",
        matte_fn=lambda index, frame, seed: np.ones(mask.shape, dtype=np.float32),
    )
    gap = load_alpha(paths[0])[rows, 40:40 + width]
    assert np.mean(gap >= 0.5) <= 0.02
    assert np.all(gap[:, 2:-2] == 0)


def test_guided_matte_preserves_thin_foreground(tmp_path):
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[12:65, 15:56] = 1
    mask[32:40, 56:85] = 1
    frames, semantic = _video(tmp_path, [mask])

    # The raw matte removes three pixels from both edges of the finger.
    raw = mask.astype(np.float32)
    raw[32:35, 56:85] = 0
    raw[37:40, 56:85] = 0
    paths = matte_engine.guided_video_matte(
        frames, semantic, {0: mask}, tmp_path / "out",
        matte_fn=lambda index, frame, seed: raw,
    )
    finger = load_alpha(paths[0])[32:40, 70:82]
    assert np.all((finger >= 0.5).sum(axis=0) >= 7)
    assert np.all(finger.sum(axis=0) >= 7)


def test_guided_matte_reanchors_and_walks_backward_only_before_first_keyframe(tmp_path):
    mask = np.zeros((64, 80), dtype=np.uint8)
    mask[12:54, 20:62] = 1
    frames, semantic = _video(tmp_path, [mask] * 6)
    calls, progress = [], []

    def step(index, frame, seed):
        calls.append((index, seed is not None))
        if seed is not None:
            np.testing.assert_array_equal(seed, mask)
        if index == 3 and seed is None:
            return np.ones_like(mask, dtype=np.float32)
        return mask.astype(np.float32)

    paths = matte_engine.guided_video_matte(
        frames, semantic, {2: np.zeros_like(mask), 4: mask}, tmp_path / "out",
        matte_fn=step, progress_cb=lambda done, total: progress.append((done, total)),
    )
    assert calls == [(2, True), (3, False), (3, True), (4, True), (5, False),
                     (2, True), (1, False), (0, False)]
    assert progress == [(i, 6) for i in range(1, 7)]
    for path in paths:
        np.testing.assert_array_equal(load_alpha(path), mask)


def test_guided_matte_ema_only_in_static_band(tmp_path):
    base = np.zeros((64, 80), dtype=np.uint8)
    base[12:54, 20:62] = 1
    moved = np.roll(base, -4, axis=1)
    frames, semantic = _video(tmp_path, [base, base, moved, moved], [0, 0, 0, 30])

    def step(index, frame, seed):
        raw = (base if index < 2 else moved).astype(np.float32)
        raw[30, 17] = (0.5, 0.0, 0.5, 0.0)[index]
        raw[30, 8] = 0.5
        return raw

    paths = matte_engine.guided_video_matte(frames, semantic, {0: base}, tmp_path / "out", matte_fn=step)
    alpha = [load_alpha(path) for path in paths]
    assert np.mean((alpha[1] - alpha[0]) ** 2) == 0
    assert abs(alpha[2][30, 17] - 0.5) < 0.004
    assert alpha[3][30, 17] == 0
    assert alpha[1][30, 8] == 0
    assert abs(alpha[2][30, 8] - 0.5) < 0.004


def test_single_frame_preserves_semantic_core_and_exterior(monkeypatch):
    mask = np.zeros((64, 80), dtype=np.uint8)
    mask[12:54, 20:62] = 1
    frame = np.zeros((*mask.shape, 3), dtype=np.uint8)

    def fake_vitmatte(image, trimap):
        assert trimap[30, 30] == 255
        assert trimap[30, 9] == 0
        return np.full(mask.shape, 0.75, dtype=np.float32)

    monkeypatch.setattr(matte_engine.neural_matting, "run_vitmatte_neural", fake_vitmatte)
    alpha = matte_engine.matte_single_frame(frame, mask)
    assert alpha[30, 30] == 1
    assert alpha[30, 9] == 0
    assert alpha[30, 17] == 0.75
