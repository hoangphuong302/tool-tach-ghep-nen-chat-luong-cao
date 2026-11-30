"""Bench matting: tao case tu session, cham diem, chay pipeline, xuat bao cao.

Lenh:
  make --src-session DIR --frames A-B --out DIR [--gt-dir DIR] [--bgs a,b,...]
  make --manifest JSON
  score --case DIR --pred DIR
  run --case DIR --pipeline {sam2_track,matanyone2_legacy,engine_v2}
  report --cases DIR [DIR ...] [--dest PATH]
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BGS = ["a", "b", "c", "d", "e", "f", "c+sensor", "d+blur", "d+jpeg70"]
KEYS = ["iou", "bf", "sad_k", "mse", "grad"]
METRIC_KEYS = KEYS + ["gap_leak", "dtssd"]


def _abs(p):
    if p is None:
        return None
    return Path(p) if Path(p).is_absolute() else ROOT / p


def _flat(color, rng, h, w, sigma):
    return np.full((h, w, 3), color, np.float32) + rng.normal(0, sigma, (h, w, 3))


def _wood(rng, h, w):
    n = np.zeros((h, w), np.float32)
    for s in (4, 16, 64):
        n += cv2.resize(rng.random((s, s)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    n = (n - n.min()) / (n.max() - n.min() + 1e-6)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grain = 0.5 + 0.5 * np.sin(yy * 0.35 + 4 * n)
    t = 0.6 * grain + 0.4 * n
    c0 = np.array((40, 70, 110), np.float32)
    c1 = np.array((90, 140, 190), np.float32)
    return c0 + (c1 - c0) * t[..., None]


def _clutter(rng, h, w):
    img = np.full((h, w, 3), 200, np.uint8)
    for _ in range(60):
        col = tuple(int(v) for v in rng.integers(0, 256, 3))
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        if rng.random() < 0.5:
            cv2.rectangle(img, p1, p2, col, -1)
        else:
            cv2.line(img, p1, p2, col, int(rng.integers(1, 6)))
    for x in range(0, w, 24):
        img[:, x:x + 6] = 0
    for _ in range(40):
        org = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        col = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.putText(img, "ABC xyz 123", org, cv2.FONT_HERSHEY_SIMPLEX,
                    float(rng.uniform(0.5, 1.5)), col, int(rng.integers(1, 3)))
    return img


def make_bg(kind, h, w, t=0):
    base = kind.split("+")[0]
    rng = np.random.default_rng(zlib.crc32(base.encode()))
    if base == "a":
        img = _flat((140, 172, 224), rng, h, w, 2)
    elif base == "b":
        img = _flat((205, 225, 235), rng, h, w, 2)
    elif base == "c":
        img = _wood(rng, h, w)
    elif base == "d":
        img = _clutter(rng, h, w)
    elif base == "e":
        img = _flat((18, 18, 22), rng, h, w, 3)
    elif base == "f":
        tex = _wood(rng, 2 * h, 2 * w)
        s = 1 + 0.0015 * t
        dx, dy = -0.8 * t, -0.4 * t
        M = np.float32([[s, 0, w - s * w / 2 + dx], [0, s, h - s * h / 2 + dy]])
        img = cv2.warpAffine(tex, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    else:
        raise ValueError("bg khong ho tro: " + kind)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_case(src, frames, out, gt_dir=None, bgs=None):
    src, out = Path(src), Path(out)
    gt_dir = Path(gt_dir) if gt_dir else src / "tracked_masks"
    bgs = list(bgs) if bgs else list(DEFAULT_BGS)
    start, end = frames
    gts = {}
    for i in range(start, end + 1):
        gp = gt_dir / f"{i:05d}.png"
        gt = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            raise FileNotFoundError("thieu alpha dap an: " + str(gp))
        gts[i] = gt
    h, w = gts[start].shape
    dirs = []
    for kind in bgs:
        base = kind.split("+")[0]
        variants = kind.split("+")[1:]
        kd = out / kind.replace("+", "_")
        (kd / "frames").mkdir(parents=True, exist_ok=True)
        (kd / "gt_alpha").mkdir(parents=True, exist_ok=True)
        bg_static = make_bg(kind, h, w, 0) if base != "f" else None
        for i in range(start, end + 1):
            fp = src / "src_frames" / f"{i:05d}.jpg"
            frame = cv2.imread(str(fp))
            if frame is None:
                raise FileNotFoundError("thieu frame nguon: " + str(fp))
            if frame.shape[:2] != (h, w) or gts[i].shape != (h, w):
                raise ValueError("khac kich thuoc frame %d" % i)
            alpha = gts[i].astype(np.float32)[..., None] / 255
            bg = bg_static if bg_static is not None else make_bg(kind, h, w, i - start)
            fg = frame.astype(np.float32) * alpha
            comp = np.clip(fg + bg.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
            if "sensor" in variants:
                noise = np.random.default_rng(i).normal(0, 4, comp.shape)
                comp = np.clip(comp.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            if "blur" in variants:
                comp = cv2.GaussianBlur(comp, (3, 3), 1)
            if "jpeg70" in variants:
                ok, buf = cv2.imencode(".jpg", comp, [cv2.IMWRITE_JPEG_QUALITY, 70])
                comp = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            cv2.imwrite(str(kd / "frames" / f"{i:05d}.jpg"), comp, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(kd / "gt_alpha" / f"{i:05d}.png"), gts[i])
        meta = {
            "bg": base, "bg_name": kind, "variants": variants,
            "source": str(src), "gt_source": str(gt_dir),
            "frames": [start, end],
            "keyframes": [start] + list(range(start + 60, end + 1, 60)),
            "size": [h, w], "generator": "matte_bench v1",
        }
        (kd / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        dirs.append(kd)
    return dirs


def _boundary(m):
    m8 = m.astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    return (cv2.dilate(m8, k) - cv2.erode(m8, k)).astype(bool)


def _bf(pb, gb):
    bp, bgb = _boundary(pb), _boundary(gb)
    if not bp.any() and not bgb.any():
        return 1.0
    if not bp.any() or not bgb.any():
        return 0.0
    dg = cv2.distanceTransform((~bgb).astype(np.uint8), cv2.DIST_L2, 5)
    dp = cv2.distanceTransform((~bp).astype(np.uint8), cv2.DIST_L2, 5)
    prec = float(np.mean(dg[bp] <= 2))
    rec = float(np.mean(dp[bgb] <= 2))
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def _grad(x):
    b = cv2.GaussianBlur(x, (0, 0), 1.4)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1)
    return np.hypot(gx, gy)


def _gap_leak(pb, gb):
    h, w = gb.shape
    k = max(3, int(round(0.04 * np.hypot(h, w))) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(gb.astype(np.uint8), cv2.MORPH_CLOSE, ker).astype(bool)
    region = closed & ~gb
    n = region.sum()
    if n == 0:
        return None
    return float((pb & region).sum() / n)


def bf_score(p, g):
    return _bf(np.asarray(p) > 0.5, np.asarray(g) > 0.5)


def frame_metrics(p, g):
    p = np.asarray(p, np.float32)
    g = np.asarray(g, np.float32)
    pb, gb = p > 0.5, g > 0.5
    union = (pb | gb).sum()
    iou = float((pb & gb).sum() / union) if union else 1.0
    gp, gg = _grad(p), _grad(g)
    return {
        "iou": iou,
        "bf": _bf(pb, gb),
        "sad_k": float(np.abs(p - g).sum() / 1000),
        "mse": float(np.mean((p - g) ** 2)),
        "grad": float(np.sum((gp - gg) ** 2) / 1000),
        "gap_leak": _gap_leak(pb, gb),
    }


def dtssd(ps, gs):
    if len(ps) < 2:
        return 0.0
    vals = [np.mean(((ps[t] - ps[t - 1]) - (gs[t] - gs[t - 1])) ** 2) * 1000
            for t in range(1, len(ps))]
    return float(np.mean(vals))


def score_arrays(preds, gts):
    rows = [frame_metrics(p, g) for p, g in zip(preds, gts)]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in KEYS}
    leaks = [r["gap_leak"] for r in rows if r["gap_leak"] is not None]
    summary["gap_leak"] = float(np.mean(leaks)) if leaks else None
    summary["dtssd"] = dtssd(preds, gts)
    return summary, rows


def _load_alpha(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(str(path))
    return img.astype(np.float32) / 255


def _gt(case, i):
    return cv2.imread(str(Path(case) / "gt_alpha" / f"{i:05d}.png"), cv2.IMREAD_GRAYSCALE)


def _meta(case):
    return json.loads((Path(case) / "meta.json").read_text(encoding="utf-8"))


def score_case(case, pred_dir):
    case, pred = Path(case), Path(pred_dir)
    meta = _meta(case)
    s, e = meta["frames"]
    idxs = list(range(s, e + 1))
    preds = [_load_alpha(pred / f"{i:05d}.png") for i in idxs]
    gts = [_load_alpha(case / "gt_alpha" / f"{i:05d}.png") for i in idxs]
    summary, rows = score_arrays(preds, gts)
    for r, i in zip(rows, idxs):
        r["frame"] = i
    result = {"case": str(case), "pred": str(pred), "bg": meta["bg"],
              "summary": summary, "per_frame": rows}
    (pred / "score.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["| metric | gia tri |", "|---|---|"]
    for k in METRIC_KEYS:
        v = summary[k]
        lines.append("| %s | %s |" % (k, "-" if v is None else "%.4f" % v))
    (pred / "score.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def _run_sam2(case, out):
    from src.keyframe_tracker import track_with_keyframes
    meta = _meta(case)
    s, e = meta["frames"]
    kf = {k: ((_gt(case, k) > 127).astype(np.uint8) * 255) for k in meta["keyframes"]}
    res = track_with_keyframes(case / "frames", out / "_tmp", kf, start=s, end=e, auto_detect_new=False)
    for idx, path in res.mask_paths.items():
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(out / f"{int(idx):05d}.png"), m)


def _run_matanyone2(case, out):
    from src.neural_matting import run_matanyone2_video
    meta = _meta(case)
    frames = sorted((case / "frames").glob("*.jpg"))
    kf = {k: _gt(case, k) > 127 for k in meta["keyframes"]}
    paths = run_matanyone2_video(frames, kf, out / "_tmp")
    for f, p in zip(frames, sorted(paths)):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(out / f"{int(f.stem):05d}.png"), m)


def _run_engine_v2(case, out):
    try:
        from src.matte_engine import guided_video_matte  # noqa: F401
    except ImportError as e:
        raise RuntimeError("bo qua: src/matte_engine.py chua ton tai") from e
    raise RuntimeError("chua noi adapter")


REGISTRY = {"sam2_track": _run_sam2, "matanyone2_legacy": _run_matanyone2, "engine_v2": _run_engine_v2}


def run_case(case, pipeline):
    sys.path.insert(0, str(ROOT))
    case = Path(case)
    out = case / ("pred_" + pipeline)
    out.mkdir(parents=True, exist_ok=True)
    REGISTRY[pipeline](case, out)
    return score_case(case, out)


def _fmt(v):
    return "-" if v is None else "%.4f" % v


def _find_cases(paths):
    found = []
    for p in map(Path, paths):
        if (p / "meta.json").exists():
            found.append(p)
        else:
            found += sorted(c for c in p.iterdir() if (c / "meta.json").exists())
    return found


def report(cases, dest=None):
    dest = Path(dest) if dest else ROOT / "workspace" / "bench" / "REPORT.md"
    lines = ["# Matte bench report", "",
             "| case | bg | pipeline | IoU | BF | SAD/1000 | MSE | Grad | gap leak | dtSSD |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for case in _find_cases(cases):
        for sj in sorted(case.glob("pred_*/score.json")):
            d = json.loads(sj.read_text(encoding="utf-8"))
            s = d["summary"]
            pipe = sj.parent.name[len("pred_"):]
            cells = [_fmt(s[k]) for k in METRIC_KEYS]
            lines.append("| %s | %s | %s | %s |" % (case.name, d["bg"], pipe, " | ".join(cells)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description="Matte bench: make, score, run, report.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--src-session")
    m.add_argument("--frames")
    m.add_argument("--out")
    m.add_argument("--gt-dir")
    m.add_argument("--bgs")
    m.add_argument("--manifest")
    s = sub.add_parser("score")
    s.add_argument("--case", required=True)
    s.add_argument("--pred", required=True)
    r = sub.add_parser("run")
    r.add_argument("--case", required=True)
    r.add_argument("--pipeline", required=True, choices=list(REGISTRY))
    p = sub.add_parser("report")
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--dest")
    a = ap.parse_args(argv)
    bgs = a.bgs.split(",") if a.bgs else None

    if a.cmd == "make":
        if a.manifest:
            man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
            jobs = [(c["src_session"], c["frames"], c["out"], c.get("gt_dir")) for c in man["cases"]]
        else:
            jobs = [(a.src_session, a.frames, a.out, a.gt_dir)]
        made = []
        for src, frames, out, gt in jobs:
            lo, hi = map(int, frames.split("-"))
            dirs = make_case(_abs(src), (lo, hi), _abs(out), _abs(gt), bgs)
            made += [str(d) for d in dirs]
        print(json.dumps({"made": made}, indent=2, ensure_ascii=False))
    elif a.cmd == "score":
        res = score_case(a.case, a.pred)
        print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
    elif a.cmd == "run":
        res = run_case(a.case, a.pipeline)
        print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
    elif a.cmd == "report":
        print(report(a.cases, a.dest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
