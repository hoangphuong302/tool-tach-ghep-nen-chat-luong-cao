from __future__ import annotations

from contextlib import ExitStack, nullcontext
from functools import lru_cache
from math import ceil
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from src import neural_matting
from src.keyframe_tracker import TrackingCancelled
from src.video_io import load_mask


@lru_cache(maxsize=64)
def _kernel(radius: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    k.setflags(write=False)
    return k


@lru_cache(maxsize=64)
def _opposing_kernels(radius: int) -> tuple[np.ndarray, ...]:
    straight = np.ones((1, 2 * radius + 1), dtype=np.uint8)
    diagonal = np.eye(2 * round(radius / np.sqrt(2)) + 1, dtype=np.uint8)
    kernels = (straight, straight.T.copy(), diagonal, np.fliplr(diagonal).copy())
    for k in kernels:
        k.setflags(write=False)
    return kernels


@lru_cache(maxsize=128)
def _kernel_decomp(radius: int):
    k = _kernel(radius)
    strips = []
    h = k.shape[0]
    prev = None
    y0 = 0
    for row in range(h):
        cols = np.flatnonzero(k[row])
        span = (int(cols[0]) - radius, int(cols[-1]) - radius)
        if span != prev:
            if prev is not None:
                strips.append((y0 - radius, row - 1 - radius, prev[0], prev[1]))
            y0 = row
            prev = span
    strips.append((y0 - radius, h - 1 - radius, prev[0], prev[1]))

    hws = [int(np.flatnonzero(k[radius - row])[-1]) - radius for row in range(radius + 1)]
    best_area, best_rect = -1, (0, 0, 0, 0)
    for ry in range(radius + 1):
        rx = min(hws[:ry + 1])
        area = (2 * ry + 1) * (2 * rx + 1)
        if area > best_area:
            best_area, best_rect = area, (-ry, ry, -rx, rx)
    inscribed = [best_rect]
    for frac in (0.88, 0.45):
        ry = max(0, int(round(frac * radius)))
        rx = min(hws[:ry + 1])
        inscribed.append((-ry, ry, -rx, rx))
    inscribed = tuple(dict.fromkeys(inscribed))
    ky, kx = np.nonzero(k)
    dy0, dy1, dx0, dx1 = inscribed[0]
    inscribed_k = np.ones((dy1 - dy0 + 1, dx1 - dx0 + 1), dtype=np.uint8)
    bbox_k = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
    inscribed_k.setflags(write=False)
    bbox_k.setflags(write=False)
    return (
        tuple(strips),
        inscribed,
        (ky - radius).astype(np.int32),
        (kx - radius).astype(np.int32),
        inscribed_k,
        bbox_k,
    )


def _find_nonzero_yx(mask_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = cv2.findNonZero(mask_u8)
    if pts is None:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    pts = pts.reshape(-1, 2)
    return pts[:, 1], pts[:, 0]


def _rect_any(ii: np.ndarray, rh: int, rw: int, ly: np.ndarray, lx: np.ndarray, dy0: int, dy1: int, dx0: int, dx1: int) -> np.ndarray:
    y0 = np.clip(ly + dy0, 0, rh)
    y1 = np.clip(ly + dy1 + 1, 0, rh)
    x0 = np.clip(lx + dx0, 0, rw)
    x1 = np.clip(lx + dx1 + 1, 0, rw)
    return (ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]) > 0


def _dilate_centers_at_points(
    centers: np.ndarray,
    radius: int,
    ry_pts: np.ndarray,
    rx_pts: np.ndarray,
    y0: int,
    x0: int,
    rem: np.ndarray,
    res: np.ndarray,
) -> np.ndarray:
    """Evaluate cv2.dilate(centers, _kernel(radius))[ry_pts-y0, rx_pts-x0] > 0 into res[rem]."""
    if not cv2.countNonZero(centers):
        return res
    rh, rw = centers.shape
    ly = (ry_pts - y0).astype(np.int32, copy=False)
    lx = (rx_pts - x0).astype(np.int32, copy=False)
    if radius <= 10 or (radius <= 14 and len(rem) > 20_000):
        dil = cv2.dilate(centers, _kernel(radius))
        res[rem] = dil[ly, lx] > 0
        return res

    strips, inscribed, ky, kx, inscribed_k, bbox_k = _kernel_decomp(radius)
    dil_in = cv2.dilate(centers, inscribed_k)
    hit = dil_in[ly, lx] > 0
    if hit.any():
        res[rem[hit]] = True
        keep = ~hit
        rem = rem[keep]
        if len(rem) == 0:
            return res
        ly, lx = ly[keep], lx[keep]

    dil_out = cv2.dilate(centers, bbox_k)
    possible = dil_out[ly, lx] > 0
    rem = rem[possible]
    if len(rem) == 0:
        return res
    ly, lx = ly[possible], lx[possible]

    if len(rem) * len(ky) <= 250_000:
        py = ly[:, None] + ky[None, :]
        px = lx[:, None] + kx[None, :]
        valid = (py >= 0) & (py < rh) & (px >= 0) & (px < rw)
        hit = (valid & (centers[np.clip(py, 0, rh - 1), np.clip(px, 0, rw - 1)] > 0)).any(axis=1)
        res[rem[hit]] = True
        return res

    if len(rem) > 15_000:
        dil = cv2.dilate(centers, _kernel(radius))
        res[rem] = dil[ly, lx] > 0
        return res

    ii = cv2.integral(centers, sdepth=cv2.CV_32S)
    for dy0, dy1, dx0, dx1 in inscribed[1:]:
        hit = _rect_any(ii, rh, rw, ly, lx, dy0, dy1, dx0, dx1)
        if hit.any():
            res[rem[hit]] = True
            keep = ~hit
            rem = rem[keep]
            if len(rem) == 0:
                return res
            ly, lx = ly[keep], lx[keep]
    for dy0, dy1, dx0, dx1 in strips:
        hit = _rect_any(ii, rh, rw, ly, lx, dy0, dy1, dx0, dx1)
        if hit.any():
            res[rem[hit]] = True
            keep = ~hit
            rem = rem[keep]
            if len(rem) == 0:
                return res
            ly, lx = ly[keep], lx[keep]
    return res


def _cmp_gt_u8(arr: np.ndarray, val: float) -> np.ndarray:
    if arr.size == 1:
        return (arr > val).astype(np.uint8)
    return cv2.compare(arr, val, cv2.CMP_GT)


def _cmp_le_bool(arr: np.ndarray, val: float) -> np.ndarray:
    if arr.size == 1:
        return arr <= val
    return cv2.compare(arr, val, cv2.CMP_LE) > 0


def _fits_disc_pts(distance: np.ndarray, radius: int, qy: np.ndarray, qx: np.ndarray) -> np.ndarray:
    """Exact bit-identical evaluation of _fits_disc(distance, radius)[qy, qx]."""
    if len(qy) == 0:
        return np.empty(0, dtype=bool)
    res = distance[qy, qx] > radius
    if radius <= 0:
        return res
    rem = np.flatnonzero(~res)
    if len(rem) == 0:
        return res
    H, W = distance.shape
    ry_pts, rx_pts = qy[rem], qx[rem]
    _, _, ky, kx, _, _ = _kernel_decomp(radius)
    y0, y1 = max(0, int(ry_pts.min()) - radius), min(H, int(ry_pts.max()) + radius + 1)
    x0, x1 = max(0, int(rx_pts.min()) - radius), min(W, int(rx_pts.max()) + radius + 1)
    rh, rw = y1 - y0, x1 - x0

    if len(rem) * len(ky) <= 250_000 and len(rem) * len(ky) * 4 < rh * rw:
        py = ry_pts[:, None] + ky[None, :]
        px = rx_pts[:, None] + kx[None, :]
        valid = (py >= 0) & (py < H) & (px >= 0) & (px < W)
        hit = (valid & (distance[np.clip(py, 0, H - 1), np.clip(px, 0, W - 1)] > radius)).any(axis=1)
        res[rem[hit]] = True
        return res

    roi = distance[y0:y1, x0:x1]
    centers = _cmp_gt_u8(roi, float(radius)) if rh * rw <= 8_000_000 else (roi > radius).astype(np.uint8)
    return _dilate_centers_at_points(centers, radius, ry_pts, rx_pts, y0, x0, rem, res)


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
    centers = _cmp_gt_u8(distance, float(radius))
    return cv2.dilate(centers, _kernel(radius)) > 0


def _edge_band_roi(
    distance: np.ndarray,
    base_radius: int,
    expand_mask: np.ndarray | None,
    delta: int,
    active: np.ndarray,
    minimum: int,
    limit: int,
    exclude_gt_min: np.ndarray | None = None,
) -> np.ndarray:
    if expand_mask is None or base_radius >= minimum:
        base_lim = min(base_radius, minimum)
        band = active & _cmp_le_bool(distance, float(base_lim))
    else:
        le_base = _cmp_le_bool(distance, float(base_radius))
        le_exp = _cmp_le_bool(distance, float(min(base_radius + delta, minimum)))
        band = active & (le_base | (expand_mask & le_exp))

    if limit <= minimum:
        return band

    le_base = _cmp_le_bool(distance, float(base_radius))
    if expand_mask is None:
        le_width = le_base
    else:
        le_exp = _cmp_le_bool(distance, float(base_radius + delta))
        le_width = le_base | (expand_mask & le_exp)

    cand = active & ~band & le_width
    if exclude_gt_min is not None:
        cand &= ~exclude_gt_min
    cy, cx = _find_nonzero_yx(cand.view(np.uint8))
    if len(cy) == 0:
        return band

    d_pts = distance[cy, cx]
    if expand_mask is None:
        r_pts: np.ndarray | int = base_radius
    else:
        r_pts = np.where(expand_mask[cy, cx], base_radius + delta, base_radius).astype(np.int16)

    for width in range(minimum + 2, limit + 2, 2):
        width = min(width, limit)
        if isinstance(r_pts, int):
            elig = d_pts <= min(r_pts, width)
        else:
            elig = d_pts <= np.minimum(r_pts, width)
        if not elig.any():
            continue
        e_idx = np.flatnonzero(elig)
        diameter_radius = ceil(width / 0.7)
        hit = _fits_disc_pts(distance, diameter_radius, cy[e_idx], cx[e_idx])
        if hit.any():
            h_idx = e_idx[hit]
            band[cy[h_idx], cx[h_idx]] = True
            keep = np.ones(len(cy), dtype=bool)
            keep[h_idx] = False
            cy = cy[keep]
            cx = cx[keep]
            if len(cy) == 0:
                break
            d_pts = d_pts[keep]
            if not isinstance(r_pts, int):
                r_pts = r_pts[keep]
    return band


def _edge_band(distance: np.ndarray, radius: np.ndarray, minimum: int) -> np.ndarray:
    # Sample inscribed disc diameters in steps of two pixels of band width.
    # Measuring from the current pixel alone gives the distance to one edge,
    # even on the side of a region that is wide enough for the full band.
    band = distance <= np.minimum(radius, minimum)
    limit = int(radius.max())
    if limit <= minimum:
        return band
    cand = ~band & (distance <= radius)
    cy, cx = _find_nonzero_yx(cand.view(np.uint8))
    if len(cy) == 0:
        return band
    d_pts = distance[cy, cx]
    r_pts = radius[cy, cx]
    for width in range(minimum + 2, limit + 2, 2):
        width = min(width, limit)
        elig = d_pts <= np.minimum(r_pts, width)
        if not elig.any():
            continue
        e_idx = np.flatnonzero(elig)
        hit = _fits_disc_pts(distance, ceil(width / 0.7), cy[e_idx], cx[e_idx])
        if hit.any():
            h_idx = e_idx[hit]
            band[cy[h_idx], cx[h_idx]] = True
            keep = np.ones(len(cy), dtype=bool)
            keep[h_idx] = False
            cy, cx = cy[keep], cx[keep]
            if len(cy) == 0:
                break
            d_pts, r_pts = d_pts[keep], r_pts[keep]
    return band


def _band_radius(shape: tuple[int, int]) -> int:
    return max(6, round(0.006 * np.hypot(*shape)))


def _opposing_edges(padded_mask: np.ndarray, radius: int) -> np.ndarray:
    enclosed = np.zeros_like(padded_mask)
    for kernel in _opposing_kernels(radius):
        enclosed |= cv2.morphologyEx(padded_mask, cv2.MORPH_CLOSE, kernel)
    return enclosed


def _trimap_geometry(mask_u8, confidence, band_px):
    mask = (np.asarray(mask_u8) > 0).astype(np.uint8)
    radius = _band_radius(mask.shape) if band_px is None else max(0, int(band_px))
    h, w = mask.shape
    nz = cv2.countNonZero(mask)
    if radius == 0 or nz == 0 or nz == h * w:
        return mask * 255, None, None, None

    foreground = mask.view(bool)
    fx0, fy0, fw, fh = cv2.boundingRect(mask)
    fx1, fy1 = fx0 + fw, fy0 + fh

    close_radius = round(0.04 * np.hypot(h, w))
    narrow_radius = max(10, radius)
    padding = max(close_radius, narrow_radius)
    delta = max(1, radius // 2)
    max_width = radius + (delta if confidence is not None else 0)

    # Inside distance is identically 0 outside [fy0:fy1, fx0:fx1]; 2px zero guard
    # preserves exact DIST_MASK_5 chamfer values on interior sides.
    iy0, iy1 = max(0, fy0 - 2), min(h, fy1 + 2)
    ix0, ix1 = max(0, fx0 - 2), min(w, fx1 + 2)
    inside_roi = _distance(mask[iy0:iy1, ix0:ix1])

    # Both recess and across_channel are mathematically guaranteed False outside [fy0:fy1, fx0:fx1].
    # Build only the needed ROI of the replicated-border mask.
    op_margin = 2 * narrow_radius
    pad_need = max(close_radius + 2, op_margin)
    ry0 = -padding if fy0 == 0 else max(-padding, fy0 - pad_need)
    ry1 = h + padding if fy1 == h else min(h + padding, fy1 + pad_need)
    rx0 = -padding if fx0 == 0 else max(-padding, fx0 - pad_need)
    rx1 = w + padding if fx1 == w else min(w + padding, fx1 + pad_need)
    sy0, sy1 = max(0, ry0), min(h, ry1)
    sx0, sx1 = max(0, rx0), min(w, rx1)
    padded_roi = cv2.copyMakeBorder(
        mask[sy0:sy1, sx0:sx1],
        sy0 - ry0, ry1 - sy1, sx0 - rx0, rx1 - sx1,
        cv2.BORDER_REPLICATE,
    )
    fg_in_pad = np.s_[fy0 - ry0:fy1 - ry0, fx0 - rx0:fx1 - rx0]
    fg_crop = foreground[fy0:fy1, fx0:fx1]

    pad_outside = _distance(cv2.bitwise_xor(padded_roi, 1))
    dilation_roi = cv2.compare(pad_outside, float(close_radius), cv2.CMP_LE)
    closed_distance_fg = _distance(dilation_roi)[fg_in_pad]
    recess_fg = ~fg_crop & (_cmp_gt_u8(closed_distance_fg, float(close_radius)) > 0)

    # Outside distance ROI padded enough so all outer-band & narrow-disc queries stay exact.
    # Reuse pad_outside directly whenever [oy0:oy1, ox0:ox1] lies inside [ry0:ry1, rx0:rx1]
    # (BORDER_REPLICATE outside pixels are always farther than the corresponding border pixel).
    pad_out = max(max_width + ceil(max_width / 0.7), 2 * narrow_radius) + 4
    oy0, oy1 = max(0, fy0 - pad_out), min(h, fy1 + pad_out)
    ox0, ox1 = max(0, fx0 - pad_out), min(w, fx1 + pad_out)
    if ry0 <= oy0 and ry1 >= oy1 and rx0 <= ox0 and rx1 >= ox1:
        outside_roi = pad_outside[oy0 - ry0:oy1 - ry0, ox0 - rx0:ox1 - rx0]
    else:
        outside_roi = _distance(cv2.bitwise_xor(mask[oy0:oy1, ox0:ox1], 1))

    # Tighter sub-slice of padded_roi for 1D morphological closing of radius narrow_radius.
    opy0 = max(ry0, fy0 - op_margin)
    opy1 = min(ry1, fy1 + op_margin)
    opx0 = max(rx0, fx0 - op_margin)
    opx1 = min(rx1, fx1 + op_margin)
    op_roi = padded_roi[opy0 - ry0:opy1 - ry0, opx0 - rx0:opx1 - rx0]
    fg_in_op = np.s_[fy0 - opy0:fy1 - opy0, fx0 - opx0:fx1 - opx0]
    across_fg = _opposing_edges(op_roi, narrow_radius)[fg_in_op] > 0

    # Assemble narrow_background and recess inside [oy0:oy1, ox0:ox1].
    fg_o = foreground[oy0:oy1, ox0:ox1]
    fg_in_o = np.s_[fy0 - oy0:fy1 - oy0, fx0 - ox0:fx1 - ox0]
    recess_o = np.zeros((oy1 - oy0, ox1 - ox0), dtype=bool)
    recess_o[fg_in_o] = recess_fg
    narrow_bg_o = np.zeros((oy1 - oy0, ox1 - ox0), dtype=bool)
    narrow_bg_o[fg_in_o] = ~fg_crop & across_fg
    # ~_fits_disc(outside, narrow_radius) can only be True where outside <= narrow_radius.
    nb_cand = ~fg_o & ~narrow_bg_o & _cmp_le_bool(outside_roi, float(narrow_radius))
    ny, nx = _find_nonzero_yx(nb_cand.view(np.uint8))
    if len(ny):
        fits_nb = _fits_disc_pts(outside_roi, narrow_radius, ny, nx)
        narrow_bg_o[ny[~fits_nb], nx[~fits_nb]] = True

    limit = radius
    expand_o: np.ndarray | None = None
    expand_i: np.ndarray | None = None
    if confidence is not None:
        low_conf = np.asarray(confidence) < 0.5
        if cv2.countNonZero(low_conf.view(np.uint8)):
            cand_expand_o = low_conf[oy0:oy1, ox0:ox1] & ~recess_o & ~narrow_bg_o
            if cv2.countNonZero(cand_expand_o.view(np.uint8)):
                limit = radius + delta
                expand_o = cand_expand_o
                expand_i = expand_o[iy0 - oy0:iy1 - oy0, ix0 - ox0:ix1 - ox0]
            elif cv2.countNonZero(low_conf.view(np.uint8)) > cv2.countNonZero(
                low_conf[oy0:oy1, ox0:ox1].view(np.uint8)
            ):
                # Rare edge case: low_conf only exists outside [oy0:oy1, ox0:ox1],
                # which still raises width.max() in the original loop.
                limit = radius + delta

    fg_i = foreground[iy0:iy1, ix0:ix1]
    inner_band_i = _edge_band_roi(inside_roi, radius, expand_i, delta, fg_i, 1, limit)
    outer_band_o = _edge_band_roi(
        outside_roi, radius, expand_o, delta, ~fg_o, 2, limit, exclude_gt_min=(recess_o | narrow_bg_o)
    )

    trimap = mask * 255
    trimap[iy0:iy1, ix0:ix1][inner_band_i] = 128
    trimap[oy0:oy1, ox0:ox1][outer_band_o] = 128

    # Keep fractional coverage in the two-pixel edge of a narrow channel,
    # tapering towards clear background instead of accepting opaque fills.
    protected_o = outer_band_o & narrow_bg_o
    protected_edge = np.zeros((h, w), dtype=bool)
    protected_edge[oy0:oy1, ox0:ox1] = protected_o
    edge_ceiling = np.maximum(0.0, (3.0 - outside_roi[protected_o]) / 6.0)

    thin_foreground_edge = np.zeros((h, w), dtype=bool)
    thin_cand = inner_band_i & _cmp_le_bool(inside_roi, 4.0)
    ty, tx = _find_nonzero_yx(thin_cand.view(np.uint8))
    if len(ty):
        fits_thin = _fits_disc_pts(inside_roi, 4, ty, tx)
        thin_foreground_edge[ty[~fits_thin] + iy0, tx[~fits_thin] + ix0] = True
    return trimap, protected_edge, edge_ceiling, thin_foreground_edge


def build_trimap(mask_u8, confidence=None, band_px=None) -> np.ndarray:
    """Mark definite background, uncertain edges, and definite foreground."""
    trimap, _, _, _ = _trimap_geometry(mask_u8, confidence, band_px)
    return trimap


def constrain_alpha(alpha: np.ndarray, trimap: np.ndarray) -> np.ndarray:
    out = np.zeros(alpha.shape, dtype=np.float32)
    out[trimap == 255] = 1.0
    band = (trimap != 0) & (trimap != 255)
    if band.any():
        out[band] = np.clip(alpha[band], 0.0, 1.0)
    return out


def _motion_confidence(frame: np.ndarray, mask: np.ndarray, prev_mask: np.ndarray, radius: int) -> np.ndarray | None:
    changed = cv2.absdiff(mask, prev_mask)
    if not cv2.countNonZero(changed):
        return None
    h, w = mask.shape
    cx, cy, cw, ch = cv2.boundingRect(changed)
    ly0, ly1 = max(0, cy - 1), min(h, cy + ch + 1)
    lx0, lx1 = max(0, cx - 1), min(w, cx + cw + 1)
    large_change_roi = cv2.erode(changed[ly0:ly1, lx0:lx1], _kernel(1))
    if not cv2.countNonZero(large_change_roi):
        return None

    bx, by, bw, bh = cv2.boundingRect(large_change_roi)
    y0, y1 = ly0 + by, ly0 + by + bh
    x0, x1 = lx0 + bx, lx0 + bx + bw
    wide_r = radius + max(1, radius // 2)
    wide_k = _kernel(wide_r)
    my0, my1 = max(0, y0 - wide_r), min(h, y1 + wide_r)
    mx0, mx1 = max(0, x0 - wide_r), min(w, x1 + wide_r)

    lc_buf = np.zeros((my1 - my0, mx1 - mx0), dtype=np.uint8)
    lc_buf[y0 - my0:y1 - my0, x0 - mx0:x1 - mx0] = large_change_roi[by:by + bh, bx:bx + bw]
    motion_roi = cv2.dilate(lc_buf, wide_k)

    sy0, sy1 = max(0, my0 - wide_r), min(h, my1 + wide_r)
    sx0, sx1 = max(0, mx0 - wide_r), min(w, mx1 + wide_r)
    gy0, gy1 = max(0, sy0 - 1), min(h, sy1 + 1)
    gx0, gx1 = max(0, sx0 - 1), min(w, sx1 + 1)
    gray_roi = cv2.cvtColor(frame[gy0:gy1, gx0:gx1], cv2.COLOR_BGR2GRAY)
    dx = cv2.Sobel(gray_roi, cv2.CV_16S, 1, 0)
    dy = cv2.Sobel(gray_roi, cv2.CV_16S, 0, 1)
    sub = np.s_[sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0]
    strong_edge = ((np.abs(dx[sub]) + np.abs(dy[sub])) >= 80).view(np.uint8)
    has_edge = cv2.dilate(strong_edge, wide_k)[my0 - sy0:my1 - sy0, mx0 - sx0:mx1 - sx0]
    low_conf_roi = (motion_roi > 0) & (has_edge == 0)
    if not cv2.countNonZero(low_conf_roi.view(np.uint8)):
        return None
    confidence = np.ones((h, w), dtype=bool)
    confidence[my0:my1, mx0:mx1] = ~low_conf_roi
    return confidence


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
                confidence = _motion_confidence(frame, mask, prev_mask, radius) if prev_mask is not None else None
                trimap, *edge_limits = _trimap_geometry(mask, confidence, radius)
                alpha = constrain_alpha(raw, trimap)
                if prev_alpha is not None:
                    still_cand = (trimap == 128) & (prev_trimap == 128) & (mask == prev_mask)
                    if confidence is not None:
                        still_cand &= confidence
                    sy, sx = _find_nonzero_yx(still_cand.view(np.uint8))
                    if len(sy):
                        diff = cv2.absdiff(frame[sy, sx], prev_frame[sy, sx]).max(axis=1)
                        keep = diff < 6
                        if keep.any():
                            ky, kx = sy[keep], sx[keep]
                            weight = (6 - diff[keep]) / 6
                            alpha[ky, kx] += weight * (prev_alpha[ky, kx] - alpha[ky, kx])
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