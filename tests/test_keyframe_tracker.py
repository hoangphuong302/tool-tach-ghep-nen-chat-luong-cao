from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.keyframe_tracker import track_with_keyframes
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
