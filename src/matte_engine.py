from __future__ import annotations

from contextlib import ExitStack, nullcontext
from math import ceil
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from src import neural_matting
from src.keyframe_tracker import TrackingCancelled
from src.video_io import load_mask


def _kernel(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _distance(region: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform(region, cv2.DIST_L2, cv2.DIST_MASK_5)


def _minimum_caliper_width(component: np.ndarray) -> float:
    """Return the minimum span of the component across any direction."""
    hull = cv2.convexHull(cv2.findNonZero(component)).reshape(-1, 2).astype(np.float64)
    if len(hull) < 3:
        return 0.0
    edges = np.roll(hull, -1, axis=0) - hull
    # The narrowest pair of parallel supporting lines includes a hull edge.
    return min(np.ptp(hull[:, 0] * dy - hull[:, 1] * dx) / np.hypot(dx, dy)
               for dx, dy in edges)


def apply_tracked_foreground_floor(
    alpha: np.ndarray,
    tracked_mask: np.ndarray,
    hole_radius: int = 7,
) -> np.ndarray:
    """Restore thin alpha holes that lie entirely near the tracked mask boundary."""
    mask = (tracked_mask > 127).astype(np.uint8)
    if mask.shape != alpha.shape:
        mask = cv2.resize(mask, alpha.shape[::-1], interpolation=cv2.INTER_NEAREST)

    hole = (mask & (alpha < 0.5)).astype(np.uint8)
    scale = min(alpha.shape) / 1080
    radius = max(1, round(hole_radius * scale))
    max_depth = 24 * scale
    max_width = 15 * scale
    offsets = np.arange(-radius, radius + 1)
    disc = (offsets[:, None] ** 2 + offsets ** 2 <= radius ** 2).astype(np.uint8)
    seeds = cv2.erode(hole, disc, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
    # Measure to background in the tracked mask, ignoring the image border.
    depth = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    protected = np.zeros(count, dtype=bool)
    protected[0] = True  # Everything outside an alpha hole.
    # One thick or deep pixel protects its entire connected hole, including narrow tails.
    protected[labels[(seeds > 0) | ((hole > 0) & (depth > max_depth))]] = True
    for label in np.flatnonzero(~protected):
        x, y, width, height = stats[label, :4]
        if min(width, height) - 1 < max_width:
            continue
        component = (labels[y:y + height, x:x + width] == label).astype(np.uint8)
        protected[label] = _minimum_caliper_width(component) >= max_width
    restore = ~protected[labels]
    corrected = alpha.copy()
    corrected[restore] = np.maximum(alpha[restore], np.minimum(depth[restore] / 1.35, 1.0))
    return corrected



def cap_alpha_to_tracked_mask(alpha: np.ndarray, tracked_mask: np.ndarray, radius: float = 3.0, falloff: float = 4.0) -> np.ndarray:
    """Cap alpha outside the tracked mask: full inside dilate(mask, radius), smooth fall to 0 over `falloff` px."""
    mask = (tracked_mask > 127).astype(np.uint8)
    if mask.shape != alpha.shape:
        mask = cv2.resize(mask, alpha.shape[::-1], interpolation=cv2.INTER_NEAREST)
    if not mask.any():
        return alpha
    scale = min(alpha.shape) / 1080
    r = radius * scale
    fall = max(1.0, falloff * scale)
    dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    gain = np.clip(1.0 - (dist - r) / fall, 0.0, 1.0)
    gain = gain * gain * (3.0 - 2.0 * gain)
    return (alpha * gain).astype(alpha.dtype)


def _fits_disc(distance: np.ndarray, radius: int) -> np.ndarray:
    # Open with a disc by expanding the set of valid disc centers.
    centers = (distance > radius).astype(np.uint8)
    return cv2.dilate(centers, _kernel(radius)) > 0


def _edge_band(distance: np.ndarray, radius: np.ndarray, minimum: int) -> np.ndarray:
    # Sample inscribed disc diameters in steps of two pixels of band width.
    # Measuring from the current pixel alone gives the distance to one edge,
    # even on the side of a region that is wide enough for the full band.
    band = distance <= np.minimum(radius, minimum)
    limit = int(radius.max())
    for width in range(minimum + 2, limit + 2, 2):
        width = min(width, limit)
        diameter_radius = ceil(width / 0.7)
        band |= (distance <= np.minimum(radius, width)) & _fits_disc(distance, diameter_radius)
    return band


def _band_radius(shape: tuple[int, int]) -> int:
    return max(6, round(0.006 * np.hypot(*shape)))


def _opposing_edges(padded_mask: np.ndarray, radius: int) -> np.ndarray:
    straight = np.ones((1, 2 * radius + 1), dtype=np.uint8)
    diagonal = np.eye(2 * round(radius / np.sqrt(2)) + 1, dtype=np.uint8)
    enclosed = np.zeros_like(padded_mask)
    for kernel in (straight, straight.T, diagonal, np.fliplr(diagonal)):
        enclosed |= cv2.morphologyEx(padded_mask, cv2.MORPH_CLOSE, kernel)
    return enclosed


def _trimap_geometry(mask_u8, confidence, band_px):
    mask = (np.asarray(mask_u8) > 0).astype(np.uint8)
    radius = _band_radius(mask.shape) if band_px is None else max(0, int(band_px))
    if radius == 0 or not mask.any() or mask.all():
        return mask * 255, None, None, None

    foreground = mask.astype(bool)
    outside = _distance(1 - mask)
    inside = _distance(mask)
    close_radius = round(0.04 * np.hypot(*mask.shape))
    narrow_radius = max(10, radius)
    padding = max(close_radius, narrow_radius)
    crop = np.s_[padding:padding + mask.shape[0], padding:padding + mask.shape[1]]
    # Replicate frame edges through both passes of the closing.
    padded = cv2.copyMakeBorder(mask, padding, padding, padding, padding, cv2.BORDER_REPLICATE)
    dilation = (_distance(1 - padded) <= close_radius).astype(np.uint8)
    closed_distance = _distance(dilation)[crop]
    recess = ~foreground & (closed_distance > close_radius)
    # A disc from an open mouth can reach the first pixels of a channel
    # even when opposing edges make the channel locally narrow.
    across_channel = _opposing_edges(padded, narrow_radius)[crop] > 0
    narrow_background = ~foreground & (across_channel | ~_fits_disc(outside, narrow_radius))

    width = np.full(mask.shape, radius, dtype=np.int16)
    if confidence is not None:
        expand = (np.asarray(confidence) < 0.5) & ~recess & ~narrow_background
        width[expand] += max(1, radius // 2)
    inner_band = foreground & _edge_band(inside, width, 1)
    outer_band = ~foreground & _edge_band(outside, width, 2)
    outer_band &= ~((recess | narrow_background) & (outside > 2))
    trimap = np.where(inner_band | outer_band, 128, mask * 255).astype(np.uint8)
    # Keep fractional coverage in the two-pixel edge of a narrow channel,
    # tapering towards clear background instead of accepting opaque fills.
    protected_edge = outer_band & narrow_background
    edge_ceiling = np.maximum(0.0, (3.0 - outside[protected_edge]) / 6.0)
    thin_foreground_edge = inner_band & ~_fits_disc(inside, 4)
    return trimap, protected_edge, edge_ceiling, thin_foreground_edge


def build_trimap(mask_u8, confidence=None, band_px=None) -> np.ndarray:
    """Mark definite background, uncertain edges, and definite foreground."""
    trimap, _, _, _ = _trimap_geometry(mask_u8, confidence, band_px)
    return trimap


def constrain_alpha(alpha: np.ndarray, trimap: np.ndarray) -> np.ndarray:
    return np.where(trimap == 255, 1.0, np.where(trimap == 0, 0.0, np.clip(alpha, 0.0, 1.0))).astype(np.float32)


def _limit_thin_edges(alpha, protected_edge, edge_ceiling, thin_foreground_edge):
    if protected_edge is not None:
        alpha[protected_edge] = np.minimum(alpha[protected_edge], edge_ceiling)
        # Leave partial coverage at the semantic edge while keeping a thin
        # feature from losing a full pixel on each opposing side.
        alpha[thin_foreground_edge] = np.maximum(alpha[thin_foreground_edge], 0.5)


def guided_video_matte(
    frame_paths, sem_masks: List[Path], keyframes: Dict[int, np.ndarray], out_dir,
    *, max_internal_size=720, reanchor_iou=0.90, progress_cb=None, cancel_cb=None,
    matte_fn=None,
) -> List[Path]:
    """Write full-resolution alphas. An injected step takes (index, BGR, seed or None)."""
    count = len(frame_paths)
    if count != len(sem_masks):
        raise ValueError("Each frame needs a tracked semantic mask.")
    if count == 0:
        return []
    anchors = {int(index) for index in keyframes if 0 <= int(index) < count}
    if not anchors:
        raise ValueError("At least one valid keyframe is required.")
    first = min(anchors)
    cv2.setNumThreads(4)

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / f"{index:05d}.png" for index in range(count)]
    processed = 0
    directions = (range(first, count), range(first, -1, -1)) if first else (range(count),)
    model_lock = neural_matting.MATTE_MODEL_LOCK if matte_fn is None else nullcontext()
    with model_lock, ExitStack() as cleanup:
        for reverse, indices in enumerate(directions):
            prev_frame = prev_mask = prev_alpha = prev_trimap = None
            for index in indices:
                if cancel_cb is not None and cancel_cb():
                    raise TrackingCancelled("Đã hủy tạo alpha.")
                if matte_fn is None:
                    stepper = neural_matting.MatAnyone2Stepper(max_internal_size)
                    matte_fn = stepper
                    cleanup.callback(stepper.close)
                frame = cv2.imread(str(frame_paths[index]))
                if frame is None:
                    raise FileNotFoundError(f"Cannot read frame: {frame_paths[index]}")
                mask = load_mask(sem_masks[index])
                h, w = frame.shape[:2]
                if (h, w) != mask.shape:
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                if index in anchors:
                    raw = matte_fn(index, frame, mask)
                else:
                    raw = matte_fn(index, frame, None)
                    predicted = raw > 0.5
                    semantic = mask > 0
                    union = np.count_nonzero(predicted | semantic)
                    iou = np.count_nonzero(predicted & semantic) / union if union else 1.0
                    if iou < reanchor_iou:
                        raw = matte_fn(index, frame, mask)

                radius = _band_radius(mask.shape)
                confidence = None
                if prev_mask is not None:
                    changed = cv2.absdiff(mask, prev_mask)
                    large_change = cv2.erode(changed, _kernel(1))
                    if large_change.any():
                        wide_kernel = _kernel(radius + max(1, radius // 2))
                        motion = cv2.dilate(large_change, wide_kernel) > 0
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        dx = cv2.Sobel(gray, cv2.CV_16S, 1, 0)
                        dy = cv2.Sobel(gray, cv2.CV_16S, 0, 1)
                        edge_strength = cv2.dilate(np.abs(dx) + np.abs(dy), wide_kernel)
                        confidence = ~(motion & (edge_strength < 80))
                trimap, *edge_limits = _trimap_geometry(mask, confidence, radius)
                alpha = constrain_alpha(raw, trimap)
                if prev_alpha is not None:
                    change = cv2.absdiff(frame, prev_frame).max(axis=2)
                    still_band = (trimap == 128) & (prev_trimap == 128) & (mask == prev_mask) & (change < 6)
                    if confidence is not None:
                        still_band &= confidence
                    weight = (6 - change[still_band]) / 6
                    alpha[still_band] += weight * (prev_alpha[still_band] - alpha[still_band])
                _limit_thin_edges(alpha, *edge_limits)
                prev_frame, prev_mask, prev_alpha, prev_trimap = frame, mask, alpha, trimap

                if reverse and index == first:
                    continue
                encoded = np.rint(alpha * 255).astype(np.uint8)
                if not cv2.imwrite(str(paths[index]), encoded, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"Cannot write alpha: {paths[index]}")
                processed += 1
                if progress_cb is not None:
                    progress_cb(processed, count)

    return paths


def matte_single_frame(frame_bgr, sem_mask, *, engine="vitmatte") -> np.ndarray:
    """Refine the uncertain band of a semantic mask for a live preview."""
    h, w = frame_bgr.shape[:2]
    mask = (sem_mask > 0).astype(np.uint8)
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    trimap, *edge_limits = _trimap_geometry(mask, None, None)
    if not np.any(trimap == 128):
        return mask.astype(np.float32)
    with neural_matting.MATTE_MODEL_LOCK:
        if engine == "vitmatte":
            raw = neural_matting.run_vitmatte_neural(frame_bgr, trimap)
        elif engine == "birefnet":
            raw = neural_matting.run_birefnet_matting(frame_bgr, max_size=768)
        else:
            raise ValueError(f"Unknown preview matte engine: {engine}")
    alpha = constrain_alpha(mask if raw is None else raw, trimap)
    _limit_thin_edges(alpha, *edge_limits)
    return alpha