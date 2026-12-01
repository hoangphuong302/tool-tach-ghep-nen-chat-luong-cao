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


def test_tracked_foreground_floor_feathers_thin_details_and_preserves_gaps():
    mask = np.zeros((640, 360), dtype=np.uint8)
    mask[100:500, 80:280] = 255
    mask[105:120, 281:284] = 255
    alpha = (mask > 127).astype(np.float32)
    alpha[100:500, 80:82] = 0.0
    alpha[105:120, 281:284] = 0.0
    alpha[180, 80] = 0.95

    result = matte_engine.apply_tracked_foreground_floor(alpha, mask)

    assert 0.5 < result[200, 80] < result[200, 81] == 1.0
    assert result[200, 180] == 1.0
    assert result[180, 80] == alpha[180, 80]
    assert result[112, 282] == 1.0
    np.testing.assert_array_equal(result[mask == 0], alpha[mask == 0])
    assert np.all(result >= alpha)


def test_tracked_foreground_floor_preserves_whole_thick_hole_with_thin_tail():
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[20:280, 20:25] = 255
    alpha = (mask > 127).astype(np.float32)
    alpha[180:240, 20:25] = 0.2
    alpha[130:180, 22:23] = 0.3
    alpha[50:80, 22:23] = 0.1

    result = matte_engine.apply_tracked_foreground_floor(alpha, mask)

    np.testing.assert_array_equal(result[130:240], alpha[130:240])
    assert np.all(result[50:80, 22:23] == 1.0)
    assert np.all(result >= alpha)


def test_tracked_foreground_floor_fills_both_strip_orientations_and_preserves_deep_holes():
    mask = np.zeros((320, 320), dtype=np.uint8)
    mask[40:280, 40:280] = 255
    alpha = (mask > 127).astype(np.float32)
    alpha[60:180, 40:43] = 0.2
    alpha[40:43, 60:180] = 0.2
    alpha[60:180, 100:101] = 0.1

    result = matte_engine.apply_tracked_foreground_floor(alpha, mask)

    np.testing.assert_array_equal(result[60:180, 40:43], result[40:43, 60:180].T)
    assert np.all(result[60:180, 40:43] > 0.5)
    np.testing.assert_array_equal(result[60:180, 100:101], alpha[60:180, 100:101])


def test_tracked_foreground_floor_does_not_count_image_edge_as_mask_boundary():
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[:, :300] = 255
    alpha = (mask > 127).astype(np.float32)
    alpha[60:180, :2] = 0.2
    alpha[60:180, 298:300] = 0.2

    result = matte_engine.apply_tracked_foreground_floor(alpha, mask)

    np.testing.assert_array_equal(result[60:180, :2], alpha[60:180, :2])
    assert np.all(result[60:180, 298:300] > 0.5)


def test_tracked_foreground_floor_preserves_shallow_hole_with_wide_span():
    mask = np.zeros((320, 320), dtype=np.uint8)
    mask[40:280, 40:47] = 255
    alpha = (mask > 127).astype(np.float32)
    # A thin L fits no disc, but its span is wide and lies near the mask boundary.
    alpha[100:140, 40] = 0.2
    alpha[139, 40:47] = 0.2

    result = matte_engine.apply_tracked_foreground_floor(alpha, mask)
    rotated = matte_engine.apply_tracked_foreground_floor(
        cv2.rotate(alpha, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE))

    np.testing.assert_array_equal(result, alpha)
    np.testing.assert_array_equal(cv2.rotate(rotated, cv2.ROTATE_90_COUNTERCLOCKWISE), result)


@pytest.mark.parametrize("short_side, radius", [(540, 4), (1080, 7)])
def test_tracked_foreground_floor_scales_hole_radius_to_alpha_resolution(short_side, radius):
    mask = np.zeros((short_side, short_side + 100), dtype=np.uint8)
    mask[20:-20, 100:100 + 2 * radius + 1] = 255
    alpha = (mask > 127).astype(np.float32)
    alpha[100:180, 100:100 + 2 * radius - 1] = 0.1
    alpha[250:330, 100:100 + 2 * radius + 1] = 0.2

    result = matte_engine.apply_tracked_foreground_floor(alpha, mask)

    assert np.all(result[100:180, 100:100 + 2 * radius - 1] > 0.5)
    np.testing.assert_array_equal(result[250:330, 100:100 + 2 * radius + 1],
                                  alpha[250:330, 100:100 + 2 * radius + 1])


def test_tracked_foreground_floor_resizes_grayscale_track_without_lowering_alpha():
    mask = np.full((150, 200), 127, dtype=np.uint8)
    mask[10:140, 10:190] = 128
    alpha = np.full((300, 400), 0.13, dtype=np.float32)
    alpha[20:280, 20:380] = 0.75
    alpha[60:180, 20:21] = 0.2
    before = alpha.copy()

    result = matte_engine.apply_tracked_foreground_floor(alpha, mask)

    assert result[100, 20] > 0.5
    assert result[100, 100] == alpha[100, 100]
    assert np.all(result >= alpha)
    np.testing.assert_array_equal(result[:20], alpha[:20])
    np.testing.assert_array_equal(alpha, before)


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


def test_cap_alpha_to_tracked_mask_keeps_near_edge_and_trims_far_leak():
    from src.matte_engine import cap_alpha_to_tracked_mask

    mask = np.zeros((100, 100), np.uint8)
    mask[:, :50] = 255
    alpha = np.ones((100, 100), np.float32)
    capped = cap_alpha_to_tracked_mask(alpha, mask, radius=3.0 * 1080 / 100)
    assert capped[:, :50].min() == 1.0
    assert capped[50, 52] == 1.0  # inside the dilation radius
    assert capped[50, 99] == 0.0  # far outside
    assert np.all(np.diff(capped[50, 50:]) <= 1e-6)  # smooth, monotonic fall
