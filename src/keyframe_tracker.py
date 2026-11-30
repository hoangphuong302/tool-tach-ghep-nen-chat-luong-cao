from __future__ import annotations

import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import torch

from download_checkpoints import ensure_best_sam2_checkpoint
from src.segmentation import (
    DEFAULT_CKPT_DIR,
    _detect_hands_device_priors,
    _fill_mask_holes,
    _init_sam2_video_state_bounded,
    clear_vram,
    release_sam2_cache,
)
from src.video_io import load_mask, save_mask


class TrackingCancelled(RuntimeError):
    pass


@dataclass
class TrackResult:
    mask_paths: Dict[int, Path]
    flags: Dict[int, str]
    auto_keyframes: Dict[int, np.ndarray]


def _frame(path):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(f"Cannot read frame: {path}")
    return frame


def _binary(mask, shape):
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.shape != shape:
        binary = cv2.resize(binary, shape[::-1], interpolation=cv2.INTER_NEAREST)
    return binary


def _kernel(diagonal, fraction):
    radius = max(1, round(diagonal * fraction))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _components(mask, min_area, limit=None):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ids = [idx for idx in range(1, count) if stats[idx, cv2.CC_STAT_AREA] >= min_area]
    ids.sort(key=lambda idx: stats[idx, cv2.CC_STAT_AREA], reverse=True)
    return [(labels == idx, centers[idx]) for idx in ids[:limit]]


def _iou(first, second):
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first & second) / union if union else 1.0


def _match_components(left, right, max_distance):
    candidates = []
    for i, (mask_a, center_a) in enumerate(left):
        for j, (mask_b, center_b) in enumerate(right):
            distance = float(np.linalg.norm(center_a - center_b))
            iou = _iou(mask_a, mask_b)
            if iou >= 0.1 or distance < max_distance:
                score = iou + 0.25 * max(0.0, 1.0 - distance / max_distance)
                candidates.append((score, i, j))

    matched_left = set()
    matches = {}
    for _, i, j in sorted(candidates, reverse=True):
        if i not in matched_left and j not in matches:
            matches[j] = i
            matched_left.add(i)
    return matches


def _add_prompts(predictor, state, boundaries, keyframes, diagonal):
    min_area = int(keyframes[boundaries[0]].size * 0.005) + 1
    first_components = []
    next_id = 10
    for frame_idx in boundaries:
        mask = keyframes[frame_idx]
        predictor.add_new_mask(inference_state=state, frame_idx=frame_idx, obj_id=1, mask=mask > 0)
        components = _components(mask, min_area, limit=6)
        matches = _match_components(first_components, components, 0.12 * diagonal)
        for index, (component, _) in enumerate(components):
            obj_id = 10 + matches[index] if index in matches else next_id
            predictor.add_new_mask(inference_state=state, frame_idx=frame_idx, obj_id=obj_id, mask=component)
            if index not in matches:
                next_id += 1
        first_components = components


def _probability(logits, shape):
    if isinstance(logits, torch.Tensor):
        return logits.reshape(-1, *shape).amax(dim=0).float().sigmoid().cpu().numpy()
    maximum = np.asarray(logits, dtype=np.float32).reshape(-1, *shape).max(axis=0)
    return 1.0 / (1.0 + np.exp(-np.clip(maximum, -80, 80)))


def _merge_directions(forward, backward, forward_weight, near_kernel):
    mask = (forward_weight * forward + (1.0 - forward_weight) * backward >= 0.5).astype(np.uint8)
    if np.any(mask):
        neighborhood = cv2.dilate(mask, near_kernel) > 0
        confident = ((forward >= 0.85) | (backward >= 0.85)).astype(np.uint8)
        count, labels = cv2.connectedComponents(confident, connectivity=8)
        touching = np.zeros(count, dtype=bool)
        touching[np.unique(labels[neighborhood])] = True
        touching[0] = False
        mask[touching[labels]] = 1
    return _fill_mask_holes(mask)


def _segments(keyframes, lo, hi, changed=None):
    indices = [None, *sorted(keyframes), None]
    for left, right in zip(indices, indices[1:]):
        first = lo if left is None else max(lo, left + 1)
        last = hi if right is None else min(hi, right - 1)
        if first <= last and (changed is None or left in changed or right in changed):
            yield left, right, first, last


def _default_refine(frame, component):
    from src.segmentation import preview_single_frame_mask

    distances = cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, 5)
    _, peak, _, center = cv2.minMaxLoc(distances)
    ys, xs = np.nonzero(distances >= 0.35 * peak)
    points = {center}
    for coords in (xs, ys):
        for extrema in (np.argmin, np.argmax):
            idx = extrema(coords)
            points.add((int(xs[idx]), int(ys[idx])))
    return preview_single_frame_mask(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), [(x, y, 1) for x, y in sorted(points)],
    )


def _lab_median(lab, mask):
    median = np.median(lab[mask > 0], axis=0).astype(np.float32)
    median[0] *= 100.0 / 255.0
    return median


def _keyframe_colors(frame, mask):
    if not np.any(mask):
        return []
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    lab, _, skin, _ = _detect_hands_device_priors(rgb)
    colors = [_lab_median(lab, mask)]
    skin &= mask > 0
    if np.any(skin):
        colors.append(_lab_median(lab, skin))
    return colors


def _sample_new_objects(
    files, lo, hi, step, paths, keyframes, rejected, foreground_colors,
    near_kernel, reject_kernel, diagonal, saliency_fn, slots, check_cancel, report,
):
    selected = {}
    previous = []
    for idx in range(lo, hi + 1, step):
        check_cancel()
        report((idx - lo) / max(1, hi - lo + 1))
        frame = _frame(files[idx])
        nearest = min(keyframes, key=lambda key: (abs(key - idx), key))
        track = load_mask(paths[idx])
        salient = (np.asarray(saliency_fn(frame)) >= 0.5).astype(np.uint8)
        if idx == nearest:
            if nearest not in rejected:
                rejected[nearest] = cv2.dilate(salient & (1 - keyframes[nearest]), reject_kernel) > 0
            previous = []
            continue
        if nearest not in rejected:
            key_salient = np.asarray(saliency_fn(_frame(files[nearest]))) >= 0.5
            excluded = (key_salient & (keyframes[nearest] == 0)).astype(np.uint8)
            rejected[nearest] = cv2.dilate(excluded, reject_kernel) > 0

        nearby = cv2.dilate(track, near_kernel) > 0
        candidates = []
        lab = None
        for component, center in _components(salient, salient.size * 0.004):
            area = np.count_nonzero(component)
            if np.count_nonzero(component & track) >= 0.25 * area:
                continue
            if np.count_nonzero(component & rejected[nearest]) > 0.5 * area:
                continue
            touches_edge = any(edge.any() for edge in (component[0], component[-1], component[:, 0], component[:, -1]))
            if not touches_edge and not np.any(component & nearby):
                if nearest not in foreground_colors:
                    foreground_colors[nearest] = _keyframe_colors(_frame(files[nearest]), keyframes[nearest])
                if lab is None:
                    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                color = _lab_median(lab, component)
                if all(np.linalg.norm(color - key_color) >= 20 for key_color in foreground_colors[nearest]):
                    continue
            candidates.append((component, center))

        matches = _match_components([entry[0] for entry in previous], candidates, 0.08 * diagonal)
        current = []
        for candidate_idx, candidate in enumerate(candidates):
            if candidate_idx not in matches:
                current.append((candidate, idx, candidate[0], False))
                continue
            _, first, first_component, handled = previous[matches[candidate_idx]]
            if not handled:
                too_close = any(abs(key - first) <= 3 for key in keyframes)
                too_close |= any(0 < abs(key - first) <= 3 for key in selected)
                if not too_close:
                    if first not in selected and len(selected) == slots:
                        return selected
                    selected[first] = selected.get(first, False) | first_component
            current.append((candidate, first, None, True))
        previous = current
    return selected


def track_with_keyframes(
    frames_dir, out_dir, keyframes: Dict[int, np.ndarray], *, start=None, end=None,
    existing: Optional[Dict[int, Path]] = None, auto_detect_new=True, sample_step=6,
    rejected_salient: Optional[Dict[int, np.ndarray]] = None,
    progress_cb=None, cancel_cb=None, predictor=None, saliency_fn=None, refine_fn=None,
) -> TrackResult:
    """Track between fixed masks, adding persistent salient objects as additional keyframes."""
    cv2.setNumThreads(4)
    files = sorted(p for p in Path(frames_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    paths = dict(existing or {})
    result = TrackResult(paths, {}, {})
    if not files or not keyframes:
        return result
    lo = max(0, int(start)) if start is not None else 0
    hi = min(len(files) - 1, int(end)) if end is not None else len(files) - 1
    if lo > hi:
        return result
    if sample_step < 1:
        raise ValueError("sample_step must be positive")
    if min(keyframes) < 0 or max(keyframes) >= len(files):
        raise ValueError("Keyframe index is outside the video")

    shape = _frame(files[0]).shape[:2]
    diagonal = float(np.hypot(*shape))
    near_kernel = _kernel(diagonal, 0.02)
    reject_kernel = _kernel(diagonal, 0.03)
    keyframes = {idx: _binary(mask, shape) for idx, mask in keyframes.items()}
    rejected = {idx: _binary(mask, shape) > 0 for idx, mask in (rejected_salient or {}).items()}
    foreground_colors = {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    areas = {}
    managed_predictor = predictor is None
    device = "cuda" if managed_predictor and torch.cuda.is_available() else "cpu"
    state = None

    def check_cancel():
        if cancel_cb and cancel_cb():
            raise TrackingCancelled("Đã hủy theo dõi")

    def report(progress, message):
        if progress_cb:
            progress_cb(progress, message)

    def write_mask(idx, mask):
        path = out_dir / f"{idx:05d}.png"
        save_mask(mask, path)
        paths[idx] = path
        areas[idx] = np.count_nonzero(mask)

    def run_pass(scratch, progress_start, progress_end, changed=None):
        segments = list(_segments(keyframes, lo, hi, changed))
        pending = set(keyframes) if changed is None else changed
        for idx in sorted(pending):
            if lo <= idx <= hi:
                check_cancel()
                write_mask(idx, keyframes[idx])

        total = sum(last - first + 1 for _, _, first, last in segments)
        written = 0

        def propagate(start_idx, count, reverse):
            output = predictor.propagate_in_video(
                state, start_frame_idx=start_idx, max_frame_num_to_track=count, reverse=reverse,
            )
            for idx, _, logits in output:
                check_cancel()
                if first <= idx <= last:
                    yield idx, _probability(logits, shape)

        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
        with torch.inference_mode(), autocast:
            for left, right, first, last in segments:
                check_cancel()
                predictor.reset_state(state)
                boundaries = [idx for idx in (left, right) if idx is not None]
                _add_prompts(predictor, state, boundaries, keyframes, diagonal)
                if left is not None and right is not None:
                    for idx, probability in propagate(left, right - left, False):
                        # 128 encodes exactly 0.5, including zero logits in both directions.
                        encoded = np.rint(probability * 254).astype(np.uint8) + 1
                        if not cv2.imwrite(str(scratch / f"{idx:05d}.png"), encoded):
                            raise OSError(f"Cannot write forward probability at frame {idx}")
                    tracked = propagate(right, right - left, True)
                elif left is None:
                    tracked = propagate(right, right - first, True)
                else:
                    tracked = propagate(left, last - left, False)

                remaining = set(range(first, last + 1))
                for idx, probability in tracked:
                    remaining.remove(idx)
                    result.flags.pop(idx, None)
                    if len(boundaries) == 2:
                        temp_path = scratch / f"{idx:05d}.png"
                        encoded = cv2.imread(str(temp_path), cv2.IMREAD_GRAYSCALE)
                        if encoded is None:
                            raise OSError(f"Missing forward probability at frame {idx}")
                        temp_path.unlink()
                        forward = (encoded.astype(np.float32) - 1) / 254.0
                        if _iou(forward > 0.5, probability > 0.5) < 0.85:
                            result.flags[idx] = "disagree"
                        weight = (right - idx) / (right - left)
                        mask = _merge_directions(forward, probability, weight, near_kernel)
                    else:
                        mask = _fill_mask_holes(probability >= 0.5)
                    write_mask(idx, mask)
                    written += 1
                    report(progress_start + (progress_end - progress_start) * written / total, "Đang theo dõi khung hình")
                if remaining:
                    raise RuntimeError(f"Tracker skipped frames {first}–{last}")
            # SAM2 stores memories for every visited frame. Drop them before saliency.
            if managed_predictor and segments:
                predictor.reset_state(state)
        report(progress_end, "Đã theo dõi khung hình")

    release_neural_models = None
    try:
        check_cancel()
        if managed_predictor:
            from sam2.build_sam import build_sam2_video_predictor
            from src.neural_matting import release_neural_models

            release_sam2_cache()
            release_neural_models()
            checkpoint, config = ensure_best_sam2_checkpoint(DEFAULT_CKPT_DIR)
            predictor = build_sam2_video_predictor(config, str(checkpoint), device=device)

        with tempfile.TemporaryDirectory(prefix="keyframe_tracker_", dir=out_dir) as temp_dir:
            scratch = Path(temp_dir)
            if managed_predictor:
                autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
                with torch.inference_mode(), autocast:
                    state = _init_sam2_video_state_bounded(predictor, files, scratch)
            else:
                state = predictor.init_state(
                    video_path=str(frames_dir), offload_video_to_cpu=True, offload_state_to_cpu=True,
                )

            run_pass(scratch, 0.0, 0.5 if auto_detect_new else 0.98)
            if auto_detect_new:
                if saliency_fn is None:
                    from src.neural_matting import run_birefnet_matting

                    def saliency_fn(frame):
                        return run_birefnet_matting(frame, max_size=512)

                refine_fn = refine_fn or _default_refine
                for round_idx in range(2):
                    slots = 8 - len(result.auto_keyframes)
                    if not slots:
                        break
                    base = 0.5 + round_idx * 0.24
                    candidates = _sample_new_objects(
                        files, lo, hi, sample_step, paths, keyframes, rejected, foreground_colors,
                        near_kernel, reject_kernel, diagonal, saliency_fn, slots, check_cancel,
                        lambda fraction: report(base + 0.12 * fraction, "Đang tìm vật thể mới"),
                    )
                    if release_neural_models is not None:
                        release_neural_models()
                    added = set()
                    for idx, component in candidates.items():
                        check_cancel()
                        track = load_mask(paths[idx])
                        refined = _binary(refine_fn(_frame(files[idx]), component), shape)
                        expanded = track | refined
                        if np.array_equal(expanded, track):
                            continue
                        keyframes[idx] = result.auto_keyframes[idx] = expanded
                        result.flags[idx] = "new_object"
                        added.add(idx)
                    if not added:
                        break
                    if managed_predictor:
                        release_sam2_cache()
                    run_pass(scratch, base + 0.12, base + 0.24, changed=added)

        for idx in range(max(0, lo - 3), min(len(files) - 1, hi + 3) + 1):
            if idx not in areas and idx in paths and Path(paths[idx]).is_file():
                areas[idx] = np.count_nonzero(load_mask(paths[idx]))
        for idx in range(lo, hi + 1):
            check_cancel()
            neighbors = [areas[frame_idx] for frame_idx in range(idx - 3, idx + 4) if frame_idx in areas]
            median = float(np.median(neighbors))
            if abs(areas[idx] - median) > 0.35 * median:
                result.flags.setdefault(idx, "area_jump")
        report(1.0, "Đã hoàn thành theo dõi")
        return result
    finally:
        if managed_predictor:
            state = predictor = None
            if release_neural_models is not None:
                release_neural_models()
            release_sam2_cache()
            clear_vram()
