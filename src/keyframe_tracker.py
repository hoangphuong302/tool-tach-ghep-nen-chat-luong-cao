from __future__ import annotations

import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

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
    refine_mask_with_sam2_negative,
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


@dataclass
class _Pocket:
    box: tuple[int, int, int, int]
    center: np.ndarray
    region: np.ndarray
    is_background: bool


_MIN_POCKET_FRACTION = 0.0003
_MIN_KEYFRAME_GAP_FRACTION = 0.0005
_FORWARD_CACHE_BYTES = 1_500_000_000
_TRACK_IN_FLIGHT = 8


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
        if len(components) < 2:
            # A single part is exactly obj 1 again; tracking it twice doubles SAM2 cost for nothing.
            components = []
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


def _encode_forward(probability):
    # Preserve exact 0.5 and the 0.97 protection cutoff in the uint16 code.
    encoded = np.rint(probability * 65534).astype(np.uint16) + 1
    cutoff = 1 + int(np.ceil(0.97 * 65534))
    exact_high = probability >= 0.97
    np.maximum(encoded, cutoff, out=encoded, where=exact_high)
    np.minimum(encoded, cutoff - 1, out=encoded, where=~exact_high)
    return encoded


def _pocket_shape(shape):
    scale = min(1.0, 640 / max(shape))
    return tuple(max(1, round(length * scale)) for length in shape)


def _color_centers(pixels):
    if not len(pixels):
        return np.empty((0, pixels.shape[-1]), dtype=np.float32)
    sample = np.ascontiguousarray(pixels[::max(1, len(pixels) // 2048)], dtype=np.float32)
    count = min(4, len(np.unique(sample, axis=0)))
    if count == 1:
        return sample[:1]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 12, 0.5)
    _, _, centers = cv2.kmeans(sample, count, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    return centers


def _color_distance(pixels, centers):
    channels = np.moveaxis(pixels, -1, 0)
    return np.minimum.reduce([
        sum((channel - value) ** 2 for channel, value in zip(channels, center))
        for center in centers
    ])


def _close_pocket_mouths(mask, kernel, *, include_edge_pockets=False):
    radius = kernel.shape[0] // 2
    padded = np.pad(mask, radius)
    sides = (
        (mask[0], padded[:radius, radius:-radius]),
        (mask[-1], padded[-radius:, radius:-radius]),
        (mask[:, 0], padded[radius:-radius, :radius].T),
        (mask[:, -1], padded[radius:-radius, -radius:].T),
    )
    for edge, pad in sides:
        occupied = np.flatnonzero(edge)
        if occupied.size:
            # Bridge mouths between foreground pixels on the edge.
            pad[:, occupied[0]:occupied[-1] + 1] = 1
    for y, x in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        ys = slice(-radius, None) if y else slice(radius)
        xs = slice(-radius, None) if x else slice(radius)
        padded[ys, xs] = mask[y, x]
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)[radius:-radius, radius:-radius]
    if include_edge_pockets:
        closed |= _enclosed_holes(padded)[radius:-radius, radius:-radius]
    return closed | mask


def _enclosed_holes(mask):
    _, labels = cv2.connectedComponents(1 - mask, connectivity=8)
    exterior = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    holes = np.ones(int(labels.max()) + 1, dtype=bool)
    holes[exterior] = False
    holes[0] = False
    return holes[labels]


def _pocket_models(bgr, mask):
    shape = _pocket_shape(mask.shape)
    reduced = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT)
    smooth = cv2.resize(bgr, shape[::-1], interpolation=cv2.INTER_AREA)
    colors = _gap_color_features(smooth)
    ring = (cv2.dilate(reduced, _kernel(np.hypot(*shape), 0.06)) > 0) & (reduced == 0)
    background = _color_centers(colors[ring])
    radius = max(1, round(3 * max(shape) / max(mask.shape)))
    core = cv2.erode(reduced, _kernel(radius, 1.0)) > 0
    foreground = colors[core]
    if len(background) and len(foreground):
        # A keyframe can already include stray pixels whose color matches the table.
        clean = _color_distance(foreground, background) >= 16
        if np.count_nonzero(clean) > len(foreground) / 2:
            foreground = foreground[clean]
    foreground = _color_centers(foreground)
    if len(foreground):
        background = _filter_gap_background(background, foreground)
    return background, foreground


def _straight_rim(mask, candidate, diagonal):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rim = np.zeros_like(mask)
    supported = np.ones_like(mask, dtype=bool)
    contour = max(contours, key=cv2.contourArea)
    polygon = cv2.approxPolyDP(contour, max(1.0, 0.0025 * diagonal), True)[:, 0]
    band_kernel = _kernel(diagonal, 0.01)
    radius = band_kernel.shape[0] // 2
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        direction = end - start
        length = np.linalg.norm(direction)
        if length < 0.05 * diagonal:
            continue
        if any(start[axis] == end[axis] and start[axis] in (0, mask.shape[1 - axis] - 1)
               for axis in (0, 1)):
            continue
        unit = direction / length
        if length >= 0.12 * diagonal:
            # A finger splits the visible contour of the same straight device edge.
            extension = np.rint(0.12 * diagonal * unit).astype(int)
            start, end = start - extension, end + extension
        line = cv2.line(np.zeros_like(mask), tuple(start), tuple(end), 1)
        band = cv2.dilate(line, band_kernel) > 0
        rim |= band
        offset = np.rint(radius * unit).astype(int)
        tangent = np.zeros_like(band_kernel)
        cv2.line(tangent, tuple(radius - offset), tuple(radius + offset), 1)
        continuous = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, tangent) > 0
        supported &= ~band | continuous
    return rim > 0, supported


def _solid_pocket(region, area):
    hull = cv2.convexHull(cv2.findNonZero(region.astype(np.uint8)))
    # The raster component includes its boundary, so measure the hull as pixels too.
    filled = cv2.fillConvexPoly(np.zeros_like(region, dtype=np.uint8), hull, 1)
    return area >= 0.55 * np.count_nonzero(filled)


def _pocket_regions(candidate, background, seeds, mask, diagonal):
    kernel = _kernel(diagonal, 0.002)  # Diameter is about 0.4% of the diagonal.
    raw = candidate
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
    # Keep measured corners on a supported boundary without restoring thin branches.
    neighbors = cv2.filter2D(candidate, -1, np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]))
    candidate |= raw & background & (neighbors >= 2)
    rim, along_rim = _straight_rim(mask, candidate, diagonal)
    min_area = _MIN_POCKET_FRACTION * mask.size
    # Preserve rim pixels unless the opening has a connected body beyond the
    # rim. Use the body shape to keep thin branches from running up the rim.
    rim_body = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, _kernel(diagonal, 0.006)) > 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    for idx, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        crop = np.s_[y:y + height, x:x + width]
        component = labels[crop] == idx
        protected = component & rim[crop] & (mask[crop] > 0)
        if protected.any():
            opening = component & rim_body[crop] & seeds[crop] & background[crop] & ~rim[crop]
            if np.count_nonzero(opening) >= min_area and np.count_nonzero(component & background[crop]) >= 0.9 * area:
                protected &= ~(rim_body[crop] & along_rim[crop])
            candidate[crop][protected] = 0

    _, labels, stats, centers = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    pockets = []
    for idx, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        if area < min_area:
            continue
        crop = np.s_[y:y + height, x:x + width]
        region = labels[crop] == idx
        if not (region & seeds[crop]).any() or not _solid_pocket(region, area):
            continue
        # The already open part of the gap cannot outvote foreground along the rim.
        covered = region & (mask[crop] > 0)
        is_background = (np.count_nonzero(region & background[crop]) >= 0.70 * area
                         and np.count_nonzero(covered & background[crop]) >= 0.70 * np.count_nonzero(covered))
        pockets.append(_Pocket((x, y, width, height), centers[idx], region, is_background))
    return pockets


def _pocket_color_support(colors, seeds, fringe, bg_model, fg_model, radius):
    search = seeds | fringe
    pixels = colors[search]
    d_bg = _color_distance(pixels, bg_model)
    d_fg = _color_distance(pixels, fg_model)
    background = np.zeros(seeds.shape, dtype=bool)
    background[search] = d_bg < 0.8 ** 2 * d_fg
    plausible = np.zeros(seeds.shape, dtype=bool)
    plausible[search] = d_bg < 1.15 ** 2 * d_fg
    _, labels, stats, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8), connectivity=8)
    candidate = seeds.copy()
    supported = background & seeds
    height, width = seeds.shape
    for idx, (x, y, w, h, area) in enumerate(stats[1:], start=1):
        crop = np.s_[max(0, y - radius):min(height, y + h + radius),
                     max(0, x - radius):min(width, x + w + radius)]
        opening = labels[crop] == idx
        samples = colors[crop][opening & background[crop]]
        if len(samples) < max(1, 0.5 * area):
            continue
        # Match the exposed color of this pocket instead of borrowing a remote
        # background cluster that may also describe the device or a shadow.
        local_model = np.median(samples, axis=0, keepdims=True)
        nearby = cv2.dilate(opening.astype(np.uint8), _kernel(radius, 1.0)) > 0
        possible = nearby & fringe[crop] & plausible[crop]
        local_distance = _color_distance(colors[crop][possible], local_model)
        loose = possible.copy()
        loose[possible] = local_distance < 22 ** 2
        strict = possible.copy()
        strict[possible] = local_distance < 16 ** 2
        candidate[crop] |= loose
        supported[crop] |= strict & background[crop]
    return candidate, supported


def carve_background_pockets(mask, bgr, bg_model, fg_model, diag):
    """Classify and trim entire connected background pockets."""
    diag["pockets"] = []
    if not len(bg_model) or not len(fg_model) or not np.any(mask):
        return mask
    shape = _pocket_shape(mask.shape)
    diagonal = np.hypot(*shape)
    reduced = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT)
    if not reduced.any():
        return mask
    band_kernel = _kernel(diagonal, 0.02)
    close = _close_pocket_mouths(reduced, band_kernel, include_edge_pockets=True)
    seeds = ((close > 0) & (reduced == 0)) | _enclosed_holes(reduced)
    if not seeds.any():
        return mask
    # Color guides a geometric pocket's extent, then votes on the whole region.
    near_seeds = cv2.dilate(seeds.astype(np.uint8), band_kernel) > 0
    fringe = near_seeds & (close > 0) & (cv2.erode(reduced, band_kernel) == 0) & (reduced > 0)
    smooth = cv2.resize(bgr, shape[::-1], interpolation=cv2.INTER_AREA)
    candidate, background = _pocket_color_support(_gap_color_features(smooth), seeds, fringe, bg_model, fg_model,
                                                  band_kernel.shape[0] // 2)
    diag["pockets"] = _pocket_regions(candidate, background, seeds, reduced, diagonal)
    if diag.get("defer"):
        return mask
    return _apply_pockets(mask, diag["pockets"], shape)


def _gap_color_features(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    blue, green, red = cv2.split(bgr.astype(np.float32))
    return np.dstack((lab, 0.75 * (green - blue), red - green))


def _filter_gap_background(background, foreground):
    if len(background):
        # The outside ring can include skin missed by the original mask.
        # Compare chroma separately so shadowed skin cannot train the table model.
        resembles_skin = (background[:, -1] >= 24) & (
            _color_distance(background[:, 1:], foreground[:, 1:]) < 23 ** 2
        )
        background = background[~resembles_skin]
    return background


def _keyframe_gap_candidates(frame_bgr, mask):
    shape = _pocket_shape(mask.shape)
    reduced = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST)
    bgr = cv2.resize(frame_bgr, shape[::-1], interpolation=cv2.INTER_AREA)
    colors = _gap_color_features(bgr)
    diagonal = np.hypot(*shape)
    ring_kernel = _kernel(diagonal, 0.06)
    band_kernel = _kernel(diagonal, 0.02)
    ring = (cv2.dilate(reduced, ring_kernel) > 0) & (reduced == 0)
    core = cv2.erode(reduced, _kernel(diagonal, 0.03)) > 0
    exterior = _color_centers(colors[ring])
    if not len(exterior) or not core.any():
        return [], None
    clean_core = core & (_color_distance(colors, exterior) >= 12 ** 2)
    fg = _color_centers(colors[clean_core if clean_core.any() else core])
    bg = _filter_gap_background(exterior, fg)
    if not len(bg):
        return [], None
    d_bg = _color_distance(colors, bg)
    d_fg = _color_distance(colors, fg)

    strong_bg = d_bg < 0.60 ** 2 * d_fg
    provisional = reduced & (~strong_bg).astype(np.uint8)
    open_geometry = _close_pocket_mouths(provisional, band_kernel) & (1 - provisional)
    unpadded_close = cv2.morphologyEx(reduced, cv2.MORPH_CLOSE, band_kernel)
    edge_mouths = _close_pocket_mouths(reduced, band_kernel) & (1 - (unpadded_close | reduced))
    known_seeds = ((edge_mouths > 0) | _enclosed_holes(reduced)) & strong_bg
    # Restrict growth around existing openings to avoid following reflections
    # past the pocket and along a device rim.
    known_kernel = _kernel(diagonal, 0.006)
    known_bg = cv2.dilate(known_seeds.astype(np.uint8), known_kernel) > 0
    seed = (strong_bg | known_bg) & (d_bg < 0.8 ** 2 * d_fg) & (reduced > 0)
    pockets = []
    min_area = max(3, round(reduced.size * 0.0001))
    for component, _ in _components(seed.astype(np.uint8), min_area):
        reaches_edge = any(side.any() for side in
                           (component[0], component[-1], component[:, 0], component[:, -1]))
        known_model = None
        if not (reaches_edge and (component & open_geometry).any()):
            component &= known_bg
            if not component.any():
                continue
            nearby_opening = (cv2.dilate(component.astype(np.uint8), known_kernel) > 0) & known_seeds
            if not nearby_opening.any():
                continue
            known_model = np.median(colors[nearby_opening], axis=0, keepdims=True)
            component[component] = _color_distance(colors[component], known_model) < 18 ** 2
        near = (cv2.dilate(component.astype(np.uint8), ring_kernel) > 0) & ring
        local_bg = _filter_gap_background(_color_centers(colors[near]), fg)
        if len(local_bg):
            d_bg[component] = _color_distance(colors[component], np.vstack((bg, local_bg)))
        confident = component & (d_bg < 0.65 ** 2 * d_fg)
        # One coarse pixel of separation leaves SAM2 room to find the boundary.
        pocket_core = cv2.erode(confident.astype(np.uint8), _kernel(diagonal, 0.002)) > 0
        if pocket_core.any():
            pockets.append((component, pocket_core, known_model))
    return pockets, d_fg < 0.75 ** 2 * d_bg


def heal_keyframe_gaps(frame_bgr, mask, *, refine_fn=None):
    """Remove small background pockets from a keyframe using negative SAM2 prompts."""
    shape = frame_bgr.shape[:2]
    original = _binary(mask, shape)
    info = {"removed_px": 0, "pockets": 0}
    if not original.any():
        return original, info
    pockets, confident_fg = _keyframe_gap_candidates(frame_bgr, original)
    if not pockets:
        return original, info

    halo_kernel = _kernel(np.hypot(*confident_fg.shape), 0.004)
    allowed = np.zeros(shape, dtype=bool)
    bg_delta = np.zeros(shape, dtype=np.uint8)
    for candidate, core, known_model in pockets:
        halo = cv2.dilate(candidate.astype(np.uint8), halo_kernel) > 0
        support = (candidate | (halo & ~confident_fg)).astype(np.uint8)
        local = (cv2.resize(support, shape[::-1], interpolation=cv2.INTER_NEAREST) & original) > 0
        if known_model is not None and local.any():
            # Compare against the visible opening at full resolution so a thin
            # nearby device rim is protected even when a coarse pixel mixes it in.
            pixels = _gap_color_features(frame_bgr[local][:, None])[:, 0]
            local[local] = _color_distance(pixels, known_model) < 18 ** 2
        allowed |= local
        bg_delta |= cv2.resize(core.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST) & local

    if not bg_delta.any():
        return original, info
    info["pockets"] = len(pockets)
    refine = refine_fn or refine_mask_with_sam2_negative
    refined = _binary(refine(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), original, None, bg_delta), shape)
    removed = (original > 0) & (refined == 0) & allowed
    removed_px = int(np.count_nonzero(removed))
    if removed_px > 0.08 * np.count_nonzero(original):
        return original, info
    healed = original.copy()
    healed[removed] = 0
    info["removed_px"] = removed_px
    return healed, info


def _apply_pockets(mask, pockets, shape):
    remove = _pocket_removal(pockets, shape, mask.shape)
    return mask if remove is None else mask & (1 - remove)


def _pocket_removal(pockets, shape, full_shape):
    remove = np.zeros(shape, dtype=np.uint8)
    for pocket in pockets:
        if pocket.is_background:
            x, y, width, height = pocket.box
            remove[y:y + height, x:x + width] |= pocket.region
    if remove.any():
        return cv2.resize(remove, full_shape[::-1], interpolation=cv2.INTER_LINEAR)
    return None


def _pocket_matches(first, second, max_distance):
    x, y, width, height = first.box
    other_x, other_y, other_width, other_height = second.box
    intersection = (
        max(0, min(x + width, other_x + other_width) - max(x, other_x))
        * max(0, min(y + height, other_y + other_height) - max(y, other_y))
    )
    union = width * height + other_width * other_height - intersection
    distance = np.linalg.norm(first.center - second.center)
    score = intersection / union + 0.25 * max(0, 1 - distance / max_distance)
    return score if intersection / union >= 0.1 or distance < max_distance else 0


def _vote_pockets(window, target, shape):
    mask, pockets = window[target]
    voted = []
    radius = max(1.0, 0.025 * np.hypot(*shape))
    for pocket in pockets:
        if not pocket.is_background:
            continue
        votes = [True]
        for idx, (_, others) in window.items():
            if idx == target or abs(target - idx) > 3 or not others:
                continue
            score, position = max((_pocket_matches(pocket, other, radius), pos)
                                  for pos, other in enumerate(others))
            if score > 0:
                votes.append(others[position].is_background)
        if sum(votes) >= len(votes) / 2:
            voted.append(pocket)
    return _apply_pockets(mask, voted, shape)


def _merge_directions(forward, backward, forward_weight, near_kernel, bgr, models, diag):
    mask = (forward_weight * forward + (1.0 - forward_weight) * backward >= 0.5).astype(np.uint8)
    carve_background_pockets(mask, bgr, *models, diag)
    if np.any(mask):
        neighborhood = cv2.dilate(mask, near_kernel) > 0
        confident = ((forward >= 0.85) | (backward >= 0.85)).astype(np.uint8)
        count, labels = cv2.connectedComponents(confident, connectivity=8)
        touching = np.zeros(count, dtype=bool)
        touching[np.unique(labels[neighborhood])] = True
        touching[0] = False
        mask |= touching[labels].astype(np.uint8)
    return _fill_mask_holes(mask, bgr=bgr)


def _keyframe_has_carveable_gap(mask, pockets, shape):
    for pocket in pockets:
        removal = _pocket_removal([pocket], shape, mask.shape)
        if removal is not None:
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask & removal, connectivity=8)
            if np.any(stats[1:, cv2.CC_STAT_AREA] >= _MIN_KEYFRAME_GAP_FRACTION * mask.size):
                return True
    return False


def _protect_consistent_foreground(pockets, mask, shape, confident):
    # Veto a pocket as a whole. Restoring selected pixels leaves a ragged edge.
    for pocket in pockets:
        removal = _pocket_removal([pocket], shape, mask.shape)
        if removal is not None:
            changed = mask & removal
            area = np.count_nonzero(changed)
            if area and np.count_nonzero(changed & confident) > 0.5 * area:
                pocket.is_background = False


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
    changed: Optional[Iterable[int]] = None,
    rejected_salient: Optional[Dict[int, np.ndarray]] = None,
    progress_cb=None, cancel_cb=None, predictor=None, saliency_fn=None, refine_fn=None,
    color_pocket_carve=False, frame_cb=None,
) -> TrackResult:
    """Track between fixed masks, adding persistent salient objects as additional keyframes.

    Foreground/background semantics come from the keyframes (fix wrong keyframes with
    `heal_keyframe_gaps`, which uses SAM2 negative prompts). Per-frame colour carving is
    off by default: it misreads light device bezels as background and speckles the edge.
    With `changed`, retrack only segments adjacent to those keyframes and retain other
    `existing` mask paths. This requires `auto_detect_new=False`.
    """
    if changed is not None and auto_detect_new:
        raise ValueError("changed requires auto_detect_new=False")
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
    pocket_shape = _pocket_shape(shape)
    diagonal = float(np.hypot(*shape))
    near_kernel = _kernel(diagonal, 0.02)
    reject_kernel = _kernel(diagonal, 0.03)
    keyframes = {idx: _binary(mask, shape) for idx, mask in keyframes.items()}
    rejected = {idx: _binary(mask, shape) > 0 for idx, mask in (rejected_salient or {}).items()}
    foreground_colors = {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    areas = {}
    pocket_models = {}
    prompts = {}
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
        if frame_cb is not None:
            frame_cb(idx, path)

    def prepare_prompt(idx):
        if idx not in prompts:
            original = keyframes[idx]
            if not color_pocket_carve:
                pocket_models[idx] = None
                prompts[idx] = original
                return original
            bgr = _frame(files[idx])
            pocket_models[idx] = _pocket_models(bgr, original)
            diag = {}
            prompt = carve_background_pockets(original, bgr, *pocket_models[idx], diag)
            prompts[idx] = prompt
            if idx in result.auto_keyframes:
                result.auto_keyframes[idx] = prompt
            elif _keyframe_has_carveable_gap(original, diag["pockets"], pocket_shape):
                result.flags[idx] = "keyframe_gap"
        return prompts[idx]

    def run_pass(scratch, progress_start, progress_end, changed=None):
        segments = list(_segments(keyframes, lo, hi, changed))
        pending = set(keyframes) if changed is None else keyframes.keys() & changed
        for idx in sorted(pending):
            if lo <= idx <= hi:
                check_cancel()
                prepare_prompt(idx)
                write_mask(idx, keyframes[idx])

        total = sum(last - first + 1 for _, _, first, last in segments)
        completed = 0

        def advance_progress(weight):
            nonlocal completed
            completed += weight
            report(progress_start + (progress_end - progress_start) * completed / total,
                   "Đang theo dõi khung hình")

        def flush(idx, window, weight):
            check_cancel()
            if color_pocket_carve:
                write_mask(idx, _vote_pockets(window, idx, pocket_shape))
            else:
                write_mask(idx, window[idx][0])
            advance_progress(weight)

        def ordered_work(pool, work, tasks):
            pending = deque()

            def consume():
                idx, future = pending.popleft()
                while not future.done():
                    check_cancel()
                    wait((future,), timeout=0.05)
                check_cancel()
                return idx, future.result()

            for task in tasks:
                pending.append((task[0], pool.submit(work, *task)))
                while pending and (len(pending) >= _TRACK_IN_FLIGHT or pending[0][1].done()):
                    yield consume()
            while pending:
                yield consume()

        def track_segment(pool, left, right, first, last, models_by_boundary):
            bidirectional = left is not None and right is not None
            cache_forward = (last - first + 1) * shape[0] * shape[1] * 2 < _FORWARD_CACHE_BYTES
            forward_codes = {}

            def propagate(start_idx, count, reverse):
                output = predictor.propagate_in_video(
                    state, start_frame_idx=start_idx, max_frame_num_to_track=count, reverse=reverse,
                )
                for idx, _, logits in output:
                    check_cancel()
                    if first <= idx <= last:
                        yield idx, _probability(logits, shape)

            def store_forward(idx, probability):
                encoded = _encode_forward(probability)
                if cache_forward:
                    return encoded
                if not cv2.imwrite(str(scratch / f"{idx:05d}.png"), encoded):
                    raise OSError(f"Cannot write forward probability at frame {idx}")
                return None

            def process_frame(idx, probability, encoded):
                bgr = _frame(files[idx])
                diag = {"defer": True, "pockets": []}
                flag = None
                if bidirectional:
                    if not cache_forward:
                        temp_path = scratch / f"{idx:05d}.png"
                        encoded = cv2.imread(str(temp_path), cv2.IMREAD_UNCHANGED)
                        if encoded is not None:
                            temp_path.unlink()
                    if encoded is None:
                        raise OSError(f"Missing forward probability at frame {idx}")
                    forward = (encoded.astype(np.float32) - 1) / 65534.0
                    if _iou(forward > 0.5, probability > 0.5) < 0.85:
                        flag = "disagree"
                    weight = (right - idx) / (right - left)
                    if color_pocket_carve:
                        nearest = min(models_by_boundary, key=lambda key: (abs(key - idx), key))
                        models = models_by_boundary[nearest]
                        mask = _merge_directions(forward, probability, weight, near_kernel, bgr, models, diag)
                        _protect_consistent_foreground(diag["pockets"], mask, pocket_shape,
                                                       (forward >= 0.97) & (probability >= 0.97))
                    else:
                        mask = (weight * forward + (1.0 - weight) * probability >= 0.5).astype(np.uint8)
                        mask = _fill_mask_holes(mask, bgr=bgr)
                else:
                    mask = (probability >= 0.5).astype(np.uint8)
                    if color_pocket_carve:
                        models = models_by_boundary[left if right is None else right]
                        carve_background_pockets(mask, bgr, *models, diag)
                    mask = _fill_mask_holes(mask, bgr=bgr)
                return mask, diag["pockets"], flag

            if bidirectional:
                for idx, encoded in ordered_work(pool, store_forward, propagate(left, right - left, False)):
                    if cache_forward:
                        forward_codes[idx] = encoded
                    advance_progress(0.5)
                tracked = propagate(right, right - left, True)
            elif left is None:
                tracked = propagate(right, right - first, True)
            else:
                tracked = propagate(left, last - left, False)

            remaining = set(range(first, last + 1))

            def track_tasks():
                for idx, probability in tracked:
                    remaining.remove(idx)
                    yield idx, probability, forward_codes.pop(idx, None)

            window = {}
            offset = -3 if right is None else 3
            weight = 0.5 if bidirectional else 1.0
            for idx, (mask, pockets, flag) in ordered_work(pool, process_frame, track_tasks()):
                result.flags.pop(idx, None)
                if flag is not None:
                    result.flags[idx] = flag
                if len(window) == 7:
                    del window[next(iter(window))]
                window[idx] = (mask, pockets)
                if idx + offset in window:
                    flush(idx + offset, window, weight)
            if remaining:
                raise RuntimeError(f"Tracker skipped frames {first}–{last}")
            for idx in window:
                distance_from_end = last - idx if offset < 0 else idx - first
                if distance_from_end < 3:
                    flush(idx, window, weight)

        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
        with torch.inference_mode(), autocast:
            for left, right, first, last in segments:
                check_cancel()
                predictor.reset_state(state)
                boundaries = [idx for idx in (left, right) if idx is not None]
                _add_prompts(predictor, state, boundaries,
                             {idx: prepare_prompt(idx) for idx in boundaries}, diagonal)
                pool = ThreadPoolExecutor(max_workers=4)
                previous_cv_threads = cv2.getNumThreads()
                try:
                    # OpenCV's thread count is process-wide; change it outside the pool.
                    cv2.setNumThreads(1)
                    models_by_boundary = {idx: pocket_models[idx] for idx in boundaries}
                    track_segment(pool, left, right, first, last, models_by_boundary)
                finally:
                    pool.shutdown(cancel_futures=True)
                    cv2.setNumThreads(previous_cv_threads)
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

            if changed is None:
                run_pass(scratch, 0.0, 0.5 if auto_detect_new else 0.98)
            else:
                run_pass(scratch, 0.0, 0.98, changed=set(changed))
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
            if changed is not None and idx not in areas:
                continue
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
