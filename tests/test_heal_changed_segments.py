import os

import numpy as np
import pytest

from src.keyframe_tracker import track_with_keyframes
from src.video_io import load_mask, save_mask
from test_keyframe_tracker import FakePredictor, _frames, _rect


@pytest.mark.parametrize(
    ("changed", "written_frames", "propagation_calls"),
    [
        ({20}, range(11, 30), [(10, 10, False), (20, 10, True), (20, 10, False), (30, 10, True)]),
        (None, range(31), [(0, 10, False), (10, 10, True), (10, 10, False), (20, 10, True),
                           (20, 10, False), (30, 10, True)]),
    ],
    ids=["heal-changed-segments", "full-track"],
)
def test_heal_retracks_segments(tmp_path, changed, written_frames, propagation_calls):
    frames = _frames(tmp_path, 31)
    old_mask = _rect(x0=3, x1=19)
    tracked_mask = _rect()
    healed_mask = _rect(x0=19, x1=35)
    keyframes = {0: tracked_mask, 10: tracked_mask, 20: healed_mask, 30: tracked_mask}
    predictor = FakePredictor(31, lambda *_: (tracked_mask, 0.99))
    out_dir = tmp_path / "out"
    existing = {}
    for idx in range(31):
        directory = out_dir if idx % 2 == 0 else tmp_path / "existing"
        path = directory / f"{idx:05d}.png"
        save_mask(old_mask, path)
        os.utime(path, (1_000_000_000, 1_000_000_000))
        existing[idx] = path
    untouched = {
        idx: (path.stat().st_mtime_ns, path.read_bytes())
        for idx, path in existing.items()
        if idx not in written_frames
    }
    writes = []

    result = track_with_keyframes(
        frames, out_dir, keyframes, existing=existing, changed=changed,
        auto_detect_new=False, predictor=predictor, frame_cb=lambda idx, _path: writes.append(idx),
    )

    assert predictor.calls == propagation_calls
    assert sorted(writes) == list(written_frames)
    assert set(result.mask_paths) == set(existing)
    for idx in written_frames:
        assert result.mask_paths[idx] == out_dir / f"{idx:05d}.png"
        np.testing.assert_array_equal(load_mask(result.mask_paths[idx]), keyframes.get(idx, tracked_mask))
    for idx, snapshot in untouched.items():
        path = result.mask_paths[idx]
        assert path == existing[idx]
        assert (path.stat().st_mtime_ns, path.read_bytes()) == snapshot


def test_heal_changed_segments_reject_auto_detection(tmp_path):
    frames = _frames(tmp_path, 1)
    mask = _rect()

    with pytest.raises(ValueError):
        track_with_keyframes(
            frames, tmp_path / "out", {0: mask}, changed={0}, auto_detect_new=True,
            predictor=FakePredictor(1, lambda *_: (mask, 0.99)),
        )
