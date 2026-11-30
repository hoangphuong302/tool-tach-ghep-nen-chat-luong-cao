from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.keyframe_tracker import _pocket_models, carve_background_pockets, heal_keyframe_gaps, track_with_keyframes
from src.video_io import load_mask


def _frames(tmp_path: Path, count: int, shape=(40, 48)) -> Path:
    root = tmp_path / "frames"
    root.mkdir()
    for idx in range(count):
        image = np.full((*shape, 3), idx, dtype=np.uint8)
        assert cv2.imwrite(str(root / f"{idx:05d}.png"), image)
    return root


def _rect(shape=(40, 48), y0=12, y1=28, x0=16, x1=32):
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y0:y1, x0:x1] = 1
    return mask


def _logits(mask, probability=0.99):
    value = np.log(probability / (1.0 - probability))
    return np.where(mask, value, -value).astype(np.float32)[None, None]


class FakePredictor:
    def __init__(self, count, output_fn):
        self.count = count
        self.output_fn = output_fn
        self.calls = []
        self.prompts = []

    def init_state(self, **_kwargs):
        return {}

    def reset_state(self, _state):
        pass

    def add_new_mask(self, inference_state, frame_idx, obj_id, mask):
        self.prompts.append((frame_idx, obj_id, np.asarray(mask).copy()))

    def propagate_in_video(self, _state, start_frame_idx, max_frame_num_to_track, reverse):
        self.calls.append((start_frame_idx, max_frame_num_to_track, reverse))
        stop = max(0, start_frame_idx - max_frame_num_to_track) if reverse else min(
            self.count - 1, start_frame_idx + max_frame_num_to_track
        )
        indices = range(start_frame_idx, stop - 1, -1) if reverse else range(start_frame_idx, stop + 1)
        for idx in indices:
            mask, probability = self.output_fn(idx, reverse, start_frame_idx)
            yield idx, [1], _logits(mask, probability)


def test_segments_use_reverse_before_first_both_between_and_forward_after_last(tmp_path):
    frames = _frames(tmp_path, 7)
    mask = _rect()
    predictor = FakePredictor(7, lambda *_: (mask, 0.99))
    result = track_with_keyframes(
        frames, tmp_path / "out", {2: mask, 4: mask}, predictor=predictor, auto_detect_new=False
    )

    assert set(result.mask_paths) == set(range(7))
    assert predictor.calls == [(2, 2, True), (2, 2, False), (4, 2, True), (4, 2, False)]


def test_two_direction_probabilities_are_weighted_and_keyframes_are_hard_locked(tmp_path):
    frames = _frames(tmp_path, 5)
    left = _rect(x0=3, x1=15)
    right = _rect(x0=33, x1=45)
    locked0 = left.copy(); locked0[1, 1] = 1
    locked4 = right.copy(); locked4[-2, -2] = 1

    def output(_idx, reverse, _start):
        return (right if reverse else left), 0.9

    result = track_with_keyframes(
        frames, tmp_path / "out", {0: locked0, 4: locked4},
        predictor=FakePredictor(5, output), auto_detect_new=False,
    )
    early = load_mask(result.mask_paths[1])
    late = load_mask(result.mask_paths[3])
    assert np.all(early[left > 0]) and not np.any(early[right > 0])
    assert np.all(late[right > 0]) and not np.any(late[left > 0])
    np.testing.assert_array_equal(load_mask(result.mask_paths[0]), locked0)
    np.testing.assert_array_equal(load_mask(result.mask_paths[4]), locked4)


def test_disagree_and_area_jump_flags(tmp_path):
    frames = _frames(tmp_path, 7)
    small = _rect(y0=16, y1=23, x0=20, x1=27)
    large = _rect(y0=3, y1=37, x0=4, x1=44)
    shifted = _rect(y0=16, y1=23, x0=4, x1=11)

    def output(idx, reverse, _start):
        if idx == 3:
            return large, 0.99
        if idx == 2 and reverse:
            return shifted, 0.99
        return small, 0.99

    result = track_with_keyframes(
        frames, tmp_path / "out", {0: small, 6: small},
        predictor=FakePredictor(7, output), auto_detect_new=False,
    )
    assert result.flags[2] == "disagree"
    assert result.flags[3] == "area_jump"


def test_new_edge_object_becomes_auto_keyframe_without_overwriting_manual(tmp_path):
    frames = _frames(tmp_path, 10)
    base = _rect()
    hand = _rect(y0=8, y1=18, x0=0, x1=7)
    predictor = FakePredictor(10, lambda *_: (base, 0.99))

    def saliency(frame):
        result = base.astype(np.float32)
        if int(frame[0, 0, 0]) >= 4:
            result[hand > 0] = 1
        return result

    result = track_with_keyframes(
        frames, tmp_path / "out", {0: base}, predictor=predictor,
        saliency_fn=saliency, refine_fn=lambda _frame, component: component,
        sample_step=2,
    )
    assert list(result.auto_keyframes) == [4]
    assert result.flags[4] == "new_object"
    assert np.all(result.auto_keyframes[4][hand > 0])
    np.testing.assert_array_equal(load_mask(result.mask_paths[0]), base)
    assert 0 not in result.auto_keyframes


def test_rejected_salient_component_is_not_auto_keyframed(tmp_path):
    frames = _frames(tmp_path, 10)
    base = _rect()
    hand = _rect(y0=8, y1=18, x0=0, x1=7)
    predictor = FakePredictor(10, lambda *_: (base, 0.99))

    def saliency(frame):
        result = base.astype(np.float32)
        if int(frame[0, 0, 0]) >= 4:
            result[hand > 0] = 1
        return result

    result = track_with_keyframes(
        frames, tmp_path / "out", {0: base}, predictor=predictor,
        saliency_fn=saliency, refine_fn=lambda _frame, component: component,
        rejected_salient={0: hand}, sample_step=2,
    )
    assert result.auto_keyframes == {}
    np.testing.assert_array_equal(load_mask(result.mask_paths[0]), base)


def test_background_pocket_is_removed_throughout_tracking(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    truths, gaps, predictions = [], [], []
    for idx in range(12):
        frame = np.full((240, 320, 3), (167, 209, 230), dtype=np.uint8)
        hand_device = _rect(frame.shape[:2], 70, 170, 95, 225)
        frame[hand_device > 0] = (91, 143, 204)
        frame[70:110, 137:183] = (97, 99, 102)
        half_width = 4 + 2 * (idx % 3)
        gap = np.zeros_like(hand_device)
        cv2.fillConvexPoly(gap, np.array([[160 - half_width, 110],
                                        [160 + half_width, 110], [160, 139]]), 1)
        frame[gap > 0] = frame[0, 0]
        assert cv2.imwrite(str(frames / f"{idx:05d}.png"), frame)
        truth = hand_device & (1 - gap)
        # A one-pixel SAM2 fringe leaves an enclosed gap whose size changes.
        prediction = truth | (gap & (1 - cv2.erode(gap, np.ones((3, 3), dtype=np.uint8))))
        truths.append(truth)
        gaps.append(gap)
        predictions.append(prediction)

    result = track_with_keyframes(
        frames, tmp_path / "out", {0: truths[0], 11: truths[11]},
        predictor=FakePredictor(12, lambda idx, *_: (predictions[idx], 0.94)),
        auto_detect_new=False, color_pocket_carve=True,
    )
    for idx, (truth, gap) in enumerate(zip(truths, gaps)):
        mask = load_mask(result.mask_paths[idx]) > 0
        assert np.count_nonzero(mask & gap) / gap.sum() < 0.05, idx
        assert np.count_nonzero(mask & truth) / truth.sum() >= 0.99, idx


def test_small_screen_icon_hole_is_filled(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    frame = np.full((240, 320, 3), (167, 209, 230), dtype=np.uint8)
    device = _rect(frame.shape[:2], 70, 170, 95, 225)
    frame[device > 0] = (80, 84, 92)
    frame[119:122, 159:162] = (130, 133, 138)
    prediction = device.copy()
    prediction[119:122, 159:162] = 0
    for idx in range(3):
        assert cv2.imwrite(str(frames / f"{idx:05d}.png"), frame)

    result = track_with_keyframes(
        frames, tmp_path / "out", {0: device, 2: device},
        predictor=FakePredictor(3, lambda *_: (prediction, 0.94)), auto_detect_new=False,
    )
    assert np.all(load_mask(result.mask_paths[1])[119:122, 159:162])


def test_manual_gap_is_flagged_but_only_the_prompt_is_carved(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    frame = np.full((160, 200, 3), (167, 209, 230), dtype=np.uint8)
    filled = _rect(frame.shape[:2], 30, 130, 35, 165)
    frame[filled > 0] = (91, 143, 204)
    gap = _rect(frame.shape[:2], 70, 90, 96, 104)
    frame[gap > 0] = frame[0, 0]
    anchor = filled & (1 - cv2.erode(gap, np.ones((3, 3), dtype=np.uint8)))
    for idx in range(3):
        assert cv2.imwrite(str(frames / f"{idx:05d}.png"), frame)
    predictor = FakePredictor(3, lambda *_: (anchor, 0.98))

    result = track_with_keyframes(
        frames, tmp_path / "out", {0: anchor, 2: anchor},
        predictor=predictor, auto_detect_new=False, color_pocket_carve=True,
    )
    assert result.flags == {0: "keyframe_gap", 2: "keyframe_gap"}
    np.testing.assert_array_equal(load_mask(result.mask_paths[0]), anchor)
    np.testing.assert_array_equal(load_mask(result.mask_paths[2]), anchor)
    for _, obj_id, prompt in predictor.prompts:
        if obj_id == 1:
            assert not np.any(prompt & gap)
    # Both directions are confident, so the tracked foreground fringe stays.
    np.testing.assert_array_equal(load_mask(result.mask_paths[1]), anchor)


def test_background_colored_device_rim_without_a_geometric_pocket_is_kept(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    frame = np.full((160, 200, 3), (167, 209, 230), dtype=np.uint8)
    device = _rect(frame.shape[:2], 30, 130, 35, 165)
    frame[device > 0] = (80, 84, 92)
    # A reflective strip in the inner device rim resembles the table exactly.
    frame[45:105, 37:39] = frame[0, 0]
    for idx in range(3):
        assert cv2.imwrite(str(frames / f"{idx:05d}.png"), frame)
    predictor = FakePredictor(3, lambda *_: (device, 0.94))

    result = track_with_keyframes(
        frames, tmp_path / "out", {0: device, 2: device},
        predictor=predictor, auto_detect_new=False,
    )
    assert result.flags == {}
    np.testing.assert_array_equal(load_mask(result.mask_paths[1]), device)
    for _, obj_id, prompt in predictor.prompts:
        if obj_id == 1:
            np.testing.assert_array_equal(prompt, device > 0)


def test_carve_keeps_the_light_device_rim_and_clears_connected_gaps():
    shape = (420, 560)
    tabletop = (181, 205, 224)
    frame = np.full((*shape, 3), tabletop, dtype=np.uint8)
    device = _rect(shape, 45, 285, 180, 331)
    rim = _rect(shape, 46, 285, 325, 331)
    hands = _rect(shape, 250, 420, 100, 431)
    hands |= _rect(shape, 151, 276, 344, 392)
    for y in (159, 225):
        cv2.ellipse(hands, (349, y), (19, 12), 0, 0, 360, 1, -1)
    gap = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(gap, np.array([[272, 300], [230, 419], [309, 419]]), 1)
    slit = _rect(shape, 170, 213, 331, 344) & (1 - hands)
    truth = (device | hands) & (1 - gap)
    frame[(hands & truth) > 0] = (115, 153, 201)
    frame[device > 0] = (73, 82, 89)
    frame[rim > 0] = (216, 218, 223)
    for y in range(128, 215, 7):
        frame[y:y + 2, 328:331] = tabletop

    # The prediction fills the rim of both real gaps, leaving their centers open.
    inset = np.ones((3, 3), dtype=np.uint8)
    enclosed = gap | slit
    prediction = truth | (enclosed & (1 - cv2.erode(enclosed, inset)))
    carved = carve_background_pockets(prediction, frame, *_pocket_models(frame, truth), {})

    for opening in (gap, slit):
        assert np.count_nonzero(carved & opening) <= 0.05 * np.count_nonzero(opening)
    assert np.all(carved[rim > 0])
    minimum_area = 0.0003 * carved.size
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - carved, connectivity=8)
    small_regions = (stats[:, cv2.CC_STAT_AREA] < minimum_area)[labels]
    assert not np.any(small_regions & prediction & (1 - carved))

    def perimeter_to_area(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
        return perimeter ** 2 / np.count_nonzero(mask)

    assert perimeter_to_area(carved) <= 1.03 * perimeter_to_area(truth)


def _filled_edge_gap(half_width, top):
    shape = (256, 320)
    tabletop = (180, 205, 224)
    frame = np.full((*shape, 3), tabletop, dtype=np.uint8)
    mask = _rect(shape, 40, shape[0], 30, 290)
    frame[mask > 0] = (117, 157, 205)
    frame[45:95, 116:206] = (80, 84, 92)
    rim = _rect(shape, 48, 92, 117, 120)
    frame[rim > 0] = tabletop
    gap = np.zeros_like(mask)
    cv2.fillConvexPoly(gap, np.array([[160, top], [160 - half_width, 255], [160 + half_width, 255]]), 1)
    frame[gap > 0] = tabletop
    return frame, mask, gap, rim


def test_heal_keyframe_gap_open_to_bottom_preserves_hands_and_device_rim():
    frame, mask, gap, rim = _filled_edge_gap(18, 171)
    foreground = mask & (1 - gap)
    seeds = []

    def refine(rgb, previous, fg_stroke, bg_delta):
        np.testing.assert_array_equal(rgb, frame[..., ::-1])
        np.testing.assert_array_equal(previous, mask)
        assert fg_stroke is None
        seeds.append(bg_delta)
        return np.zeros_like(previous)

    healed, info = heal_keyframe_gaps(frame, mask, refine_fn=refine)

    assert len(seeds) == 1
    assert 0 < seeds[0].sum() < gap.sum()
    assert not np.any(seeds[0] & foreground)
    assert np.count_nonzero(gap & (1 - healed)) / gap.sum() >= 0.95
    assert np.count_nonzero(foreground & healed) / foreground.sum() >= 0.99
    assert np.all(healed[rim > 0])
    assert info == {"removed_px": int(mask.sum() - healed.sum()), "pockets": 1}


def test_heal_keyframe_gap_rejects_removing_more_than_eight_percent():
    frame, mask, gap, _ = _filled_edge_gap(68, 137)
    assert gap.sum() > 0.08 * mask.sum()
    calls = []

    def refine(_rgb, previous, _fg_stroke, bg_delta):
        calls.append(bg_delta)
        return previous & (1 - gap)

    healed, info = heal_keyframe_gaps(frame, mask, refine_fn=refine)

    assert len(calls) == 1
    np.testing.assert_array_equal(healed, mask)
    assert info == {"removed_px": 0, "pockets": 1}


def test_heal_partly_open_gap_keeps_bright_rim_and_clears_keyframe_flag(tmp_path):
    shape = (420, 560)
    tabletop = (180, 205, 224)
    frame = np.full((*shape, 3), tabletop, dtype=np.uint8)
    foreground = _rect(shape, 90, 340, 120, 450)
    frame[foreground > 0] = (117, 157, 205)
    frame[120:157, 202:351] = (35, 33, 32)
    rim = _rect(shape, 157, 160, 202, 351)
    frame[rim > 0] = (229, 225, 224)
    gap = _rect(shape, 160, 192, 250, 282)
    exposed = _rect(shape, 163, 189, 253, 279)
    frame[gap > 0] = tabletop
    keyframe = foreground & (1 - exposed)

    healed, info = heal_keyframe_gaps(
        frame, keyframe, refine_fn=lambda _rgb, mask, _fg, _bg: np.zeros_like(mask)
    )

    assert info["pockets"] == 1
    assert np.count_nonzero(gap & healed) <= 0.05 * np.count_nonzero(gap & keyframe)
    assert np.all(healed[rim > 0])

    frames = _frames(tmp_path, 2, shape)
    for idx in range(2):
        assert cv2.imwrite(str(frames / f"{idx:05d}.png"), frame)
    result = track_with_keyframes(
        frames, tmp_path / "out", {0: keyframe, 1: healed},
        predictor=FakePredictor(2, lambda *_: (healed, 0.94)), auto_detect_new=False, color_pocket_carve=True,
    )
    assert result.flags == {0: "keyframe_gap"}
