from __future__ import annotations

from math import ceil

import cv2
import numpy as np
import pytest

from src import matte_engine


def _ref_kernel(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _ref_distance(region: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform(region, cv2.DIST_L2, cv2.DIST_MASK_5)


def _ref_fits_disc(distance: np.ndarray, radius: int) -> np.ndarray:
    centers = (distance > radius).astype(np.uint8)
    return cv2.dilate(centers, _ref_kernel(radius)) > 0


def _ref_edge_band(distance: np.ndarray, radius: np.ndarray, minimum: int) -> np.ndarray:
    band = distance <= np.minimum(radius, minimum)
    limit = int(radius.max())
    for width in range(minimum + 2, limit + 2, 2):
        width = min(width, limit)
        diameter_radius = ceil(width / 0.7)
        band |= (distance <= np.minimum(radius, width)) & _ref_fits_disc(distance, diameter_radius)
    return band


def _ref_opposing_edges(padded_mask: np.ndarray, radius: int) -> np.ndarray:
    straight = np.ones((1, 2 * radius + 1), dtype=np.uint8)
    diagonal = np.eye(2 * round(radius / np.sqrt(2)) + 1, dtype=np.uint8)
    enclosed = np.zeros_like(padded_mask)
    for kernel in (straight, straight.T, diagonal, np.fliplr(diagonal)):
        enclosed |= cv2.morphologyEx(padded_mask, cv2.MORPH_CLOSE, kernel)
    return enclosed


def _ref_trimap_geometry(mask_u8, confidence, band_px):
    mask = (np.asarray(mask_u8) > 0).astype(np.uint8)
    radius = matte_engine._band_radius(mask.shape) if band_px is None else max(0, int(band_px))
    if radius == 0 or not mask.any() or mask.all():
        return mask * 255, None, None, None

    foreground = mask.astype(bool)
    outside = _ref_distance(1 - mask)
    inside = _ref_distance(mask)
    close_radius = round(0.04 * np.hypot(*mask.shape))
    narrow_radius = max(10, radius)
    padding = max(close_radius, narrow_radius)
    crop = np.s_[padding:padding + mask.shape[0], padding:padding + mask.shape[1]]
    padded = cv2.copyMakeBorder(mask, padding, padding, padding, padding, cv2.BORDER_REPLICATE)
    dilation = (_ref_distance(1 - padded) <= close_radius).astype(np.uint8)
    closed_distance = _ref_distance(dilation)[crop]
    recess = ~foreground & (closed_distance > close_radius)
    across_channel = _ref_opposing_edges(padded, narrow_radius)[crop] > 0
    narrow_background = ~foreground & (across_channel | ~_ref_fits_disc(outside, narrow_radius))

    width = np.full(mask.shape, radius, dtype=np.int16)
    if confidence is not None:
        expand = (np.asarray(confidence) < 0.5) & ~recess & ~narrow_background
        width[expand] += max(1, radius // 2)
    inner_band = foreground & _ref_edge_band(inside, width, 1)
    outer_band = ~foreground & _ref_edge_band(outside, width, 2)
    outer_band &= ~((recess | narrow_background) & (outside > 2))
    trimap = np.where(inner_band | outer_band, 128, mask * 255).astype(np.uint8)
    protected_edge = outer_band & narrow_background
    edge_ceiling = np.maximum(0.0, (3.0 - outside[protected_edge]) / 6.0)
    thin_foreground_edge = inner_band & ~_ref_fits_disc(inside, 4)
    return trimap, protected_edge, edge_ceiling, thin_foreground_edge


def _assert_same_geometry(a, b):
    for x, y in zip(a, b):
        if x is None or y is None:
            assert x is None and y is None
        else:
            assert x.dtype == y.dtype
            assert np.array_equal(x, y)


def test_trimap_geometry_bit_identical_edge_cases():
    h, w = 220, 260
    cases = []

    # Empty, full, single-pixel corners & interior
    cases.append((np.zeros((h, w), dtype=np.uint8), None, None))
    cases.append((np.full((h, w), 255, dtype=np.uint8), None, None))
    for py, px in [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1), (1, 1), (h // 2, w // 2)]:
        m = np.zeros((h, w), dtype=np.uint8)
        m[py, px] = 255
        cases.append((m, None, None))

    # Complex mask touching bottom & right borders with recess, narrow channel, thin finger
    m = np.zeros((h, w), dtype=np.uint8)
    m[40:h, 60:180] = 255
    m[90:150, 95:103] = 0  # narrow channel
    m[150:195, 115:145] = 0  # deep recess
    m[60:64, 180:w] = 255  # thin foreground touching right edge
    m[20:40, 120:122] = 255  # 2px thin hair strand

    conf_overlap = np.ones((h, w), dtype=bool)
    conf_overlap[30:130, 80:160] = False
    conf_far_only = np.ones((h, w), dtype=bool)
    conf_far_only[0:5, 0:5] = False  # outside foreground ROI only

    for bp in (0, 1, 2, 6, 13, 24, None):
        for conf in (None, conf_overlap, conf_far_only):
            cases.append((m, conf, bp))

    for mask, conf, bp in cases:
        _assert_same_geometry(
            _ref_trimap_geometry(mask, conf, bp),
            matte_engine._trimap_geometry(mask, conf, bp),
        )


def test_trimap_geometry_bit_identical_random_shapes():
    rng = np.random.default_rng(1234)
    for _ in range(12):
        h, w = int(rng.integers(80, 240)), int(rng.integers(80, 240))
        m = np.zeros((h, w), dtype=np.uint8)
        for _ in range(int(rng.integers(2, 6))):
            cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
            ry, rx = int(rng.integers(3, max(4, h // 4))), int(rng.integers(3, max(4, w // 4)))
            cv2.ellipse(m, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 255, -1)
        for _ in range(int(rng.integers(1, 4))):
            cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
            ry, rx = int(rng.integers(2, max(3, h // 8))), int(rng.integers(2, max(3, w // 8)))
            cv2.ellipse(m, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 0, -1)
        conf = rng.random((h, w)) > 0.15
        for c in (None, conf):
            _assert_same_geometry(
                _ref_trimap_geometry(m, c, None),
                matte_engine._trimap_geometry(m, c, None),
            )


def test_motion_confidence_and_constrain_alpha_bit_identical():
    rng = np.random.default_rng(99)
    h, w = 200, 240
    frame = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    prev_mask = np.zeros((h, w), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    prev_mask[0:60, 10:80] = 255
    mask[0:64, 10:85] = 255
    mask[150:190, 180:w] = 255

    radius = 10
    changed = cv2.absdiff(mask, prev_mask)
    large_change = cv2.erode(changed, _ref_kernel(1))
    wide_k = _ref_kernel(radius + max(1, radius // 2))
    motion = cv2.dilate(large_change, wide_k) > 0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_16S, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_16S, 0, 1)
    edge_strength = cv2.dilate(np.abs(dx) + np.abs(dy), wide_k)
    ref_conf = ~(motion & (edge_strength < 80))

    got_conf = matte_engine._motion_confidence(frame, mask, prev_mask, radius)
    if got_conf is None:
        assert ref_conf.all()
    else:
        assert np.array_equal(ref_conf, got_conf)

    # constrain_alpha bit-identical
    raw = rng.uniform(-0.2, 1.2, size=(h, w)).astype(np.float32)
    trimap = matte_engine.build_trimap(mask, got_conf, radius)
    ref_alpha = np.where(
        trimap == 255, 1.0, np.where(trimap == 0, 0.0, np.clip(raw, 0.0, 1.0))
    ).astype(np.float32)
    got_alpha = matte_engine.constrain_alpha(raw, trimap)
    assert got_alpha.dtype == ref_alpha.dtype
    assert np.array_equal(ref_alpha, got_alpha)
