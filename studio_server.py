from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import shutil
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

import app as legacy_app
import src.relight_harmonizer as _relight_mod
from src.alpha_matting import (
    auto_chroma_key_mask,
    auto_seed_roto_strokes,
    extract_pixel_accurate_matte,
    refine_alpha_edge_controls,
    stabilize_alpha_temporal,
)
from src.flow_prompt_engine import (
    analyze_video_optical_profile,
    generate_matched_background_prompts,
)
from src.matte_engine import apply_tracked_foreground_floor, cap_alpha_to_tracked_mask, guided_video_matte, matte_single_frame

# Matte Engine v2 removes background gaps but still flickers more than legacy MatAnyone2
# on the reference clip; keep it opt-in until the bench shows no metric regressed.
USE_MATTE_ENGINE_V2 = os.environ.get("MATTE_ENGINE_V2", "0") == "1"
from src.matte_qa import (
    audit_and_heal_video_mattes,
    heal_universal_structural_defects,
    is_green_screen_scene,
)
from src.neural_matting import (
    MATTE_MODEL_LOCK,
    estimate_foreground_pymatting,
    release_neural_models,
    run_birefnet_matting,
    run_matanyone2_video,
)
try:
    from src.neural_matting import cap_cuda_memory_to_dedicated, uncap_cuda_memory
except ImportError:
    cap_cuda_memory_to_dedicated = lambda margin_mb=700: None
    uncap_cuda_memory = lambda: None

from src.relight_harmonizer import (
    RelightConfig,
    camera_match_params,
    composite_with_relighting,
    detect_emissive_screen_mask,
    estimate_scene_white_linear,
    transform_background_frame,
)
from src.segmentation import (
    auto_cut_semantic,
    auto_cut_universal_hybrid,
    clear_vram,
    preview_single_frame_mask,
    refine_mask_with_sam2_negative,
    release_sam2_cache,
    _fill_mask_holes,
    smart_roto_brush_refine,
    temporal_smooth_mask,
)
from src.keyframe_tracker import heal_keyframe_gaps, track_with_keyframes, TrackingCancelled
from src.spatial_align import (
    estimate_pair_similarity,
    estimate_source_camera_trajectory,
    smooth_transforms,
    warp_ai_frame,
    warp_bg_with_camera_motion,
)
from src.video_io import VideoPipeEncoder, encode_video, extract_frames, get_video_metadata, load_alpha, load_mask, save_mask

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
REMOTE_SESSIONS_DIR = ROOT_DIR / "workspace" / "remote_sessions"
REMOTE_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_CHUNK_BYTES = 16 * 1024 * 1024
# Default 0 = keep user's work-in-progress sessions until explicitly deleted via "Xóa phiên" button.
SESSION_TTL_SECONDS = max(0, int(os.environ.get("MATTING_SESSION_TTL_SECONDS", "0")))

ENGINE_MAP = {
    "matanyone2": legacy_app.MATTING_ENGINE_MATANYONE2,
    "birefnet": legacy_app.MATTING_ENGINE_BIREFNET,
    "vitmatte": legacy_app.MATTING_ENGINE_VITMATTE,
    "classic": legacy_app.MATTING_ENGINE_CLASSIC,
}

DIAG_MAP = {
    "split": legacy_app.PREVIEW_DIAG_SPLIT,
    "halo_black": legacy_app.PREVIEW_DIAG_BLACK,
    "halo_white": legacy_app.PREVIEW_DIAG_WHITE,
    "screen_mask": legacy_app.PREVIEW_DIAG_SCREEN,
}


def _resolve_engine_label(value: str) -> str:
    key = str(value or "").strip().lower()
    if key in ENGINE_MAP:
        return ENGINE_MAP[key]
    if value in ENGINE_MAP.values():
        return value
    return legacy_app.MATTING_ENGINE_MATANYONE2


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 2)


def _decode_b64_mask(b64_data: Optional[str], h: int, w: int) -> np.ndarray:
    if not b64_data:
        return np.zeros((h, w), dtype=np.uint8)
    raw_txt = str(b64_data)
    if "," in raw_txt:
        raw_txt = raw_txt.split(",", 1)[1]
    buf = np.frombuffer(base64.b64decode(raw_txt), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        return np.zeros((h, w), dtype=np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        mask = (img[..., 3] > 20) | (np.max(img[..., :3], axis=2) > 25)
    elif img.ndim == 3:
        mask = np.max(img, axis=2) > 25
    else:
        mask = img > 25
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return mask.astype(np.uint8)


def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 88) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("Không thể nén ảnh JPEG.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


@dataclass
class SessionState:
    session_id: str
    work_dir: Path
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    lock: threading.RLock = field(default_factory=threading.RLock)

    src_media: Optional[str] = None
    src_filename: str = ""
    src_is_image: bool = False
    src_frames: List[Path] = field(default_factory=list)
    fps: float = 30.0
    width: int = 0
    height: int = 0

    bg_media: Optional[str] = None
    bg_filename: str = ""
    bg_is_image: bool = False
    bg_frames: List[Path] = field(default_factory=list)
    bg_fps: float = 30.0
    bg_width: int = 0
    bg_height: int = 0

    confirmed_masks: Dict[int, Path] = field(default_factory=dict)
    undo_stacks: Dict[int, List[np.ndarray]] = field(default_factory=dict)
    birefnet_alpha_by_frame: Dict[int, np.ndarray] = field(default_factory=dict)
    tracked_masks: List[Path] = field(default_factory=list)
    keyframe_source: Dict[int, str] = field(default_factory=dict)
    track_flags: Dict[int, str] = field(default_factory=dict)
    track_stale_frames: set = field(default_factory=set)
    track_jobs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    track_revision: int = 0

    uploads: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    jobs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    matte_cache: OrderedDict = field(default_factory=OrderedDict)
    bg_cache: OrderedDict = field(default_factory=OrderedDict)
    comp_cache: OrderedDict = field(default_factory=OrderedDict)
    scene_white_cache: Dict[Tuple[object, ...], Optional[np.ndarray]] = field(default_factory=dict)
    preview_auto_cache: OrderedDict = field(default_factory=OrderedDict)
    optical_profile_cache: Optional[Tuple[Tuple[object, ...], Dict[str, Any]]] = None

    def touch(self) -> None:
        self.last_active = time.time()


class SessionStore:
    def __init__(self, base_dir: Path = REMOTE_SESSIONS_DIR, ttl_seconds: int = SESSION_TTL_SECONDS):
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._sessions: Dict[str, SessionState] = {}

    def save_meta(self, sess: SessionState) -> None:
        """Persist lightweight session metadata to disk so F5 and server restarts never lose work."""
        if not sess.work_dir.exists():
            return
        try:
            with sess.lock:
                jobs_clean: Dict[str, Dict[str, Any]] = {}
                for jid, j in sess.jobs.items():
                    jobs_clean[jid] = {
                        "job_id": str(j.get("job_id", jid)),
                        "status": str(j.get("status", "")),
                        "progress": float(j.get("progress", 0.0)),
                        "message": str(j.get("message", "")),
                        "output_path": str(j.get("output_path", "")),
                        "output_mb": float(j.get("output_mb", 0.0)),
                        "disk_mb": float(j.get("disk_mb", 0.0)),
                        "qa_report": j.get("qa_report"),
                    }
                meta = {
                    "session_id": sess.session_id,
                    "created_at": float(sess.created_at),
                    "last_active": float(sess.last_active),
                    "src_media": sess.src_media,
                    "src_filename": sess.src_filename,
                    "src_is_image": bool(sess.src_is_image),
                    "fps": float(sess.fps),
                    "width": int(sess.width),
                    "height": int(sess.height),
                    "bg_media": sess.bg_media,
                    "bg_filename": sess.bg_filename,
                    "bg_is_image": bool(sess.bg_is_image),
                    "bg_fps": float(sess.bg_fps),
                    "bg_width": int(sess.bg_width),
                    "bg_height": int(sess.bg_height),
                    "jobs": jobs_clean,
                    "keyframe_source": sess.keyframe_source,
                    "track_flags": sess.track_flags,
                    "track_stale_frames": sorted(sess.track_stale_frames),
                    "track_jobs": {jid: {k: v for k, v in j.items() if k != "cancel_event"} for jid, j in sess.track_jobs.items()},
                }
            meta_p = sess.work_dir / "session_meta.json"
            tmp_p = sess.work_dir / "session_meta.json.tmp"
            tmp_p.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            tmp_p.replace(meta_p)
        except Exception:
            pass

    def _load_from_disk(self, sid: str) -> Optional[SessionState]:
        if not sid or not all(c.isalnum() or c in ("-", "_") for c in sid):
            return None
        wdir = self.base_dir / sid
        meta_p = wdir / "session_meta.json"
        if not wdir.is_dir() or not meta_p.is_file():
            return None
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            return None

        src_dir = wdir / "src_frames"
        bg_dir = wdir / "bg_frames"
        conf_dir = wdir / "confirmed_masks"

        src_frames = sorted(
            [p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        ) if src_dir.is_dir() else []
        bg_frames = sorted(
            [p for p in bg_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        ) if bg_dir.is_dir() else []

        confirmed: Dict[int, Path] = {}
        if conf_dir.is_dir():
            for p in sorted(conf_dir.glob("conf_*.png")):
                try:
                    f_idx = int(p.stem.split("_", 1)[1])
                    confirmed[f_idx] = p
                except Exception:
                    continue

        jobs: Dict[str, Dict[str, Any]] = {}
        for jid, j in (meta.get("jobs") or {}).items():
            if not isinstance(j, dict):
                continue
            j_copy = dict(j)
            out_p = str(j_copy.get("output_path") or "")
            if j_copy.get("status") == "running":
                if out_p and Path(out_p).is_file() and Path(out_p).stat().st_size > 1024:
                    j_copy["status"] = "done"
                    j_copy["progress"] = 1.0
                else:
                    j_copy["status"] = "error"
                    j_copy["message"] = "Máy chủ vừa khởi động lại khi đang render — video gốc, nền và mask vẫn được giữ nguyên, hãy bấm Xuất lại."
            elif j_copy.get("status") == "done" and (not out_p or not Path(out_p).is_file()):
                continue
            jobs[str(jid)] = j_copy

        tracked_dir = wdir / "tracked_masks"
        tracked = [tracked_dir / f"{i:05d}.png" for i in range(len(src_frames))] if tracked_dir.is_dir() else []
        track_jobs = meta.get("track_jobs") or {}
        for j in track_jobs.values():
            if j.get("status") == "running":
                j.update(status="error", message="Máy chủ đã khởi động lại khi đang track.")
        sess = SessionState(
            session_id=sid,
            work_dir=wdir,
            created_at=float(meta.get("created_at", time.time())),
            last_active=time.time(),
            src_media=meta.get("src_media"),
            src_filename=str(meta.get("src_filename") or (Path(meta["src_media"]).name if meta.get("src_media") else "")),
            src_is_image=bool(meta.get("src_is_image", False)),
            src_frames=src_frames,
            fps=float(meta.get("fps", 30.0)),
            width=int(meta.get("width", 0)),
            height=int(meta.get("height", 0)),
            bg_media=meta.get("bg_media"),
            bg_filename=str(meta.get("bg_filename") or (Path(meta["bg_media"]).name if meta.get("bg_media") else "")),
            bg_is_image=bool(meta.get("bg_is_image", False)),
            bg_frames=bg_frames,
            bg_fps=float(meta.get("bg_fps", 30.0)),
            bg_width=int(meta.get("bg_width", 0)),
            bg_height=int(meta.get("bg_height", 0)),
            confirmed_masks=confirmed,
            tracked_masks=tracked,
            keyframe_source={k: str((meta.get("keyframe_source") or {}).get(str(k), "manual")) for k in confirmed},
            track_flags={int(k): str(v) for k, v in (meta.get("track_flags") or {}).items()},
            track_stale_frames=set(meta.get("track_stale_frames") or []),
            track_jobs=track_jobs,
            jobs=jobs,
        )
        with self._lock:
            self._sessions[sid] = sess
        return sess

    def create(self) -> SessionState:
        sid = uuid.uuid4().hex[:16]
        wdir = self.base_dir / sid
        wdir.mkdir(parents=True, exist_ok=True)
        sess = SessionState(session_id=sid, work_dir=wdir)
        with self._lock:
            self._sessions[sid] = sess
        self.save_meta(sess)
        return sess

    def get(self, sid: str) -> SessionState:
        with self._lock:
            sess = self._sessions.get(sid)
        if sess is None:
            sess = self._load_from_disk(sid)
        if sess is None or not sess.work_dir.exists():
            raise HTTPException(status_code=404, detail="Phiên làm việc không tồn tại hoặc đã được dọn dẹp.")
        sess.touch()
        return sess

    def cleanup(self, sid: str, release_gpu: bool = True) -> float:
        with self._lock:
            sess = self._sessions.pop(sid, None)
        freed_mb = 0.0
        target_dir = sess.work_dir if sess is not None else (self.base_dir / sid)
        if sess is not None:
            # Stop this session's tracking so no worker keeps the GPU busy on deleted files.
            for job in list(sess.track_jobs.values()):
                ev = job.get("cancel_event")
                if ev is not None and job.get("status") == "running":
                    ev.set()
            with sess.lock:
                sess.matte_cache.clear()
                sess.bg_cache.clear()
                sess.comp_cache.clear()
                sess.preview_auto_cache.clear()
                sess.birefnet_alpha_by_frame.clear()
                sess.undo_stacks.clear()
                sess.scene_white_cache.clear()
            sess = None
        if target_dir.exists():
            freed_mb = _dir_size_mb(target_dir)
            shutil.rmtree(target_dir, ignore_errors=True)
        if release_gpu:
            # Hand everything back to the PC: all AI models (BiRefNet/ViTMatte/MatAnyone/SAM 2),
            # VRAM, frame caches of idle sessions and freed heap pages. Skipped only while another
            # render/track is still running; the idle watcher finishes the job afterwards.
            try:
                release_idle_memory()
            except Exception:
                pass
        return freed_mb

    def sweep_expired(self) -> int:
        if self.ttl_seconds <= 0:
            return 0
        now = time.time()
        with self._lock:
            expired = [
                sid
                for sid, s in self._sessions.items()
                if (now - s.last_active) > self.ttl_seconds
                and not any(j.get("status") == "running" for j in s.jobs.values())
            ]
        for sid in expired:
            self.cleanup(sid, release_gpu=True)
        # Also remove orphan directories left from earlier runs past TTL
        for child in self.base_dir.iterdir():
            if not child.is_dir():
                continue
            with self._lock:
                tracked = child.name in self._sessions
            if not tracked:
                try:
                    age = now - child.stat().st_mtime
                    if age > self.ttl_seconds:
                        shutil.rmtree(child, ignore_errors=True)
                except OSError:
                    pass
        return len(expired)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            mem_ids = set(self._sessions.keys())
        disk_ids = {
            p.name
            for p in self.base_dir.iterdir()
            if p.is_dir() and (p / "session_meta.json").is_file()
        } if self.base_dir.exists() else set()
        return {
            "active_sessions": len(mem_ids | disk_ids),
            "total_disk_mb": _dir_size_mb(self.base_dir),
        }


STORE = SessionStore()


def _ttl_reaper_loop() -> None:
    while True:
        time.sleep(600)
        try:
            STORE.sweep_expired()
        except Exception:
            pass


_reaper_started = False

# ---------------------------------------------------------------------------
# Idle memory release: preview loads BiRefNet / ViTMatte / MatAnyone 2 / SAM 2 into RAM + VRAM
# and keeps full-HD frame caches per session. Nothing server-side notices a closed browser tab,
# so once no API request has arrived for a while and no render/track job runs, drop all of it.
# Models reload on the next preview (a few seconds); session files on disk are untouched.
# ---------------------------------------------------------------------------
IDLE_RELEASE_SECONDS = max(30, int(os.environ.get("MATTING_IDLE_RELEASE_SECONDS", "300")))
IDLE_RELEASE_AFTER_TAB_CLOSE_SECONDS = 60
_ACTIVITY = {"last": time.time(), "tab_closed_at": 0.0, "released": True}
_ACTIVITY_LOCK = threading.Lock()
_idle_watch_started = False


def _note_api_activity() -> None:
    with _ACTIVITY_LOCK:
        _ACTIVITY["last"] = time.time()
        _ACTIVITY["tab_closed_at"] = 0.0
        _ACTIVITY["released"] = False


def _any_job_running() -> bool:
    with STORE._lock:
        sessions = list(STORE._sessions.values())
    for sess in sessions:
        if any(j.get("status") == "running" for j in list(sess.jobs.values())):
            return True
        if any(j.get("status") == "running" for j in list(sess.track_jobs.values())):
            return True
    return False


def release_idle_memory() -> bool:
    """Free neural models, VRAM and in-memory frame caches. Returns False while a job runs."""
    if _any_job_running():
        return False
    with STORE._lock:
        sessions = list(STORE._sessions.values())
    for sess in sessions:
        with sess.lock:
            sess.matte_cache.clear()
            sess.bg_cache.clear()
            sess.comp_cache.clear()
            sess.preview_auto_cache.clear()
    try:
        release_neural_models()
        release_sam2_cache()
        from src import alpha_matting as _am

        _am._VITMATTE_CACHE.clear()
    except Exception:
        traceback.print_exc()
    clear_vram()
    _trim_process_working_set()
    with _ACTIVITY_LOCK:
        _ACTIVITY["released"] = True
    return True


def _kernel32():
    """kernel32 with 64-bit-safe HANDLE types (an untyped ctypes call truncates the handle)."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetPriorityClass.restype = wintypes.BOOL
    k32.SetProcessWorkingSetSize.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t]
    k32.SetProcessWorkingSetSize.restype = wintypes.BOOL
    return k32


def _trim_process_working_set() -> None:
    """Hand freed heap pages back to Windows right away instead of when memory gets tight."""
    if os.name != "nt":
        return
    try:
        import ctypes

        k32 = _kernel32()
        k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), ctypes.c_size_t(-1), ctypes.c_size_t(-1))
    except Exception:
        pass


def _idle_watch_loop() -> None:
    while True:
        time.sleep(30)
        try:
            with _ACTIVITY_LOCK:
                idle = time.time() - float(_ACTIVITY["last"])
                closed_at = float(_ACTIVITY["tab_closed_at"])
                released = bool(_ACTIVITY["released"])
            if released:
                continue
            due = idle >= IDLE_RELEASE_SECONDS or (
                closed_at > 0.0 and time.time() - closed_at >= IDLE_RELEASE_AFTER_TAB_CLOSE_SECONDS
                and idle >= IDLE_RELEASE_AFTER_TAB_CLOSE_SECONDS
            )
            if due:
                release_idle_memory()
        except Exception:
            traceback.print_exc()


def _ensure_idle_watch() -> None:
    global _idle_watch_started
    if not _idle_watch_started:
        _idle_watch_started = True
        threading.Thread(target=_idle_watch_loop, daemon=True).start()


def _set_process_priority(level: str) -> None:
    """Switch Windows process priority between active work and idle."""
    if os.name != "nt":
        return
    if level == "below_normal" and os.environ.get("MATTING_PROCESS_PRIORITY", "below_normal").lower() == "normal":
        return
    try:
        import ctypes

        priority_class = {"normal": 0x20, "below_normal": 0x4000}[level]
        k32 = _kernel32()
        k32.SetPriorityClass(k32.GetCurrentProcess(), ctypes.c_uint32(priority_class))
    except Exception:
        pass
    # GPU scheduling priority (WDDM): HIGH while working so the card serves this tool first,
    # NORMAL when idle. Works without admin (REALTIME would need it, and we never use it).
    try:
        import ctypes
        import ctypes.wintypes as wt

        gdi = ctypes.WinDLL("gdi32")
        fn = gdi.D3DKMTSetProcessSchedulingPriorityClass
        fn.argtypes = [wt.HANDLE, ctypes.c_int]
        fn.restype = ctypes.c_long
        k32 = _kernel32()
        fn(k32.GetCurrentProcess(), {"normal": 4, "below_normal": 2}[level])
    except Exception:
        pass


@contextmanager
def _heavy_job():
    try:
        _set_process_priority("normal")
    except Exception:
        pass
    try:
        cap_cuda_memory_to_dedicated()
    except Exception:
        pass
    try:
        yield
    finally:
        # Hand the machine back only when no other render/track job (any session) still needs it.
        try:
            others_running = _any_job_running()
        except Exception:
            others_running = True
        if not others_running:
            for release in (
                uncap_cuda_memory,
                release_neural_models,
                release_sam2_cache,
                clear_vram,
                _trim_process_working_set,
            ):
                try:
                    release()
                except Exception:
                    pass
            try:
                _set_process_priority("below_normal")
            except Exception:
                pass


def _is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _interactive_gpu_call(fn):
    """Run an interactive GPU request (preview, auto-cut) inside the dedicated-VRAM cap.

    Without the cap, a preview made while other apps (CapCut, Blender, games) hold VRAM lets
    Windows spill this process into shared system RAM, which makes every later preview slow.
    On OOM under the cap: drop cached models/SAM2 and retry once. Afterwards hand cached
    blocks back to the card unless a render/track job still needs them."""
    try:
        _set_process_priority("normal")
    except Exception:
        pass
    try:
        cap_cuda_memory_to_dedicated()
    except Exception:
        pass
    try:
        try:
            return fn()
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_cuda_oom(exc):
                raise
            for release in (release_neural_models, release_sam2_cache, clear_vram):
                try:
                    release()
                except Exception:
                    pass
            try:
                cap_cuda_memory_to_dedicated()
            except Exception:
                pass
            return fn()
    finally:
        try:
            if not _any_job_running():
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _set_process_priority("below_normal")
        except Exception:
            pass


def _ensure_reaper() -> None:
    global _reaper_started
    if not _reaper_started:
        _reaper_started = True
        t = threading.Thread(target=_ttl_reaper_loop, daemon=True)
        t.start()


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------
class UploadInitReq(BaseModel):
    role: str = Field(..., pattern="^(source|background)$")
    filename: str
    total_size: int = 0


class AutoCutReq(BaseModel):
    frame_idx: int = 0
    mode: str = "semantic"  # semantic (default button) | birefnet | hands_product | chroma
    engine: str = "matanyone2"
    use_pymatting_fg: bool = True


class StrokesReq(BaseModel):
    frame_idx: int = 0
    fg_mask_b64: Optional[str] = None
    bg_mask_b64: Optional[str] = None
    box_xyxy: Optional[List[int]] = None
    smart_red_subtract: bool = True
    engine: str = "matanyone2"
    use_pymatting_fg: bool = True


class FrameActionReq(BaseModel):
    frame_idx: int = 0


class HealKeyframeGapsReq(BaseModel):
    frames: Optional[List[int]] = None


class AnalyzePromptsReq(BaseModel):
    target_background_vi: str = "Quán cà phê hiện đại hoặc phòng đọc sách ánh sáng tự nhiên"
    subject_description_vi: str = ""
    use_local_llm: bool = True
    use_vision_ai: bool = True
    variation_seed: int = 0
    force_reanalyze: bool = False


class PreviewReq(BaseModel):
    frame_idx: int = 0
    diag_mode: str = "split"  # split | halo_black | halo_white | screen_mask
    max_preview_dim: int = 1080
    matting_engine: str = "matanyone2"
    use_pymatting_fg: bool = True
    trimap_radius: int = 8
    guided_radius: int = 0
    decont_strength: float = 0.95
    despill_green: bool = False
    erode_dilate: float = 0.0
    edge_preserve: float = 0.0
    edge_blur_match: float = 0.0
    ambient_color_strength: float = 1.0
    directional_light_strength: float = 0.25
    black_point_match: float = 0.20
    light_wrap_radius: int = 4
    light_wrap_strength: float = 0.20
    protect_screen: bool = True
    screen_glare: float = 0.06
    grain_match: float = 1.0
    bg_defocus: float = 0.4
    clean_ai_ghost: bool = False
    linear_compositing: bool = True
    pass2_legacy: bool = False
    # Unified Bidirectional Harmonization & 3D Contour Pixel-Level Relighting
    unified_harmonize: float = 0.65
    contour_relight: float = 0.60
    contour_relight_radius: int = 28
    sharpness_match: float = 1.0
    # Background transform, color grading & reverse light/tone matching (BG -> Source)
    bg_scale: float = 1.0
    bg_offset_x: float = 0.0
    bg_offset_y: float = 0.0
    bg_match_source: float = 0.0
    bg_brightness: float = 0.0
    bg_contrast: float = 1.0
    bg_saturation: float = 1.0
    bg_temperature: float = 0.0
    bg_tint: float = 0.0


class RenderReq(PreviewReq):
    tracking_mode: str = "Camera Motion Lock"  # Camera Motion Lock | Flow V2V Spatial Sync | Lock 1:1
    audio_choice: str = "source"  # source | background | none
    matanyone_max_size: int = 720
    auto_qa_heal: bool = True
    qa_sample_pct: float = 0.10


# ---------------------------------------------------------------------------
# Core session processing helpers
# ---------------------------------------------------------------------------
def _load_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Không thể đọc ảnh: {path}")
    return img


def _current_tracked_mask_path(sess: SessionState, f_idx: int) -> Optional[Path]:
    if f_idx not in sess.track_stale_frames and 0 <= f_idx < len(sess.tracked_masks):
        path = sess.tracked_masks[f_idx]
        if path.is_file():
            return path
    return None


def _load_session_frame_mask(sess: SessionState, f_idx: int) -> Optional[np.ndarray]:
    if f_idx in sess.confirmed_masks and sess.confirmed_masks[f_idx].is_file():
        return load_mask(sess.confirmed_masks[f_idx])
    path = _current_tracked_mask_path(sess, f_idx)
    return load_mask(path) if path is not None else None


def _keyframes(sess: SessionState) -> List[Dict[str, Any]]:
    return [{"frame": k, "source": sess.keyframe_source.get(k, "manual")} for k in sorted(sess.confirmed_masks)]


def _mark_track_stale(sess: SessionState, f_idx: int) -> None:
    keys = sorted(k for k in sess.confirmed_masks if k != f_idx)
    lo = max((k for k in keys if k < f_idx), default=0)
    hi = min((k for k in keys if k > f_idx), default=max(0, len(sess.src_frames) - 1))
    sess.track_stale_frames.update(range(lo, hi + 1))
    sess.track_revision += 1
    sess.preview_auto_cache.clear()


def _heal_mask_pinholes(mask: np.ndarray, bgr: Optional[np.ndarray]) -> Tuple[np.ndarray, int]:
    """Close speckle pinholes inside a subject mask (same rule as the roto brush: tiny enclosed holes
    whose colour matches the subject, never real gaps that show the background). Returns (mask, px filled)."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if bgr is not None and bgr.shape[:2] != m.shape:
        bgr = cv2.resize(bgr, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
    healed = _fill_mask_holes(m, bgr=bgr)
    return healed, int(np.count_nonzero(healed != m))


def _heal_tracked_pinholes(src_frames: List[Path], mask_paths: List[Path], frames: Optional[List[int]] = None) -> Dict[int, int]:
    """Check every tracked mask for interior pinholes and fix them on disk. Returns {frame: px filled}."""
    idxs = list(range(len(mask_paths))) if frames is None else [i for i in frames if 0 <= i < len(mask_paths)]

    def _one(i: int) -> Tuple[int, int]:
        p = Path(mask_paths[i])
        m = load_mask(p) if p.is_file() else None
        if m is None or not np.any(m):
            return i, 0
        healed, px = _heal_mask_pinholes(m, _load_bgr(src_frames[i]) if i < len(src_frames) else None)
        if px:
            save_mask(healed, p)
        return i, px

    with ThreadPoolExecutor(max_workers=4) as pool:
        return {i: px for i, px in pool.map(_one, idxs) if px}


def _heal_keyframe_pinholes(sess: SessionState) -> Dict[int, int]:
    """Fix pinholes in stored keyframes in place (no stale marking: the content the user chose is unchanged)."""
    fixed: Dict[int, int] = {}
    for f_idx, p in sorted(sess.confirmed_masks.items()):
        if not p.is_file() or not 0 <= f_idx < len(sess.src_frames):
            continue
        healed, px = _heal_mask_pinholes(load_mask(p), _load_bgr(sess.src_frames[f_idx]))
        if px:
            save_mask(healed, p)
            alpha = sess.birefnet_alpha_by_frame.get(f_idx)
            if alpha is not None and alpha.shape == healed.shape:
                sess.birefnet_alpha_by_frame[f_idx] = np.maximum(alpha, healed.astype(np.float32))
            fixed[f_idx] = px
    if fixed:
        sess.matte_cache.clear()
        sess.comp_cache.clear()
        sess.preview_auto_cache.clear()
    return fixed


def _save_confirmed_mask(sess: SessionState, f_idx: int, mask: np.ndarray, push_undo: bool = True, source: str = "manual", heal_pinholes: bool = True) -> Path:
    if source == "auto" and f_idx in sess.confirmed_masks and sess.keyframe_source.get(f_idx, "manual") == "manual":
        return sess.confirmed_masks[f_idx]
    _mark_track_stale(sess, f_idx)
    conf_dir = sess.work_dir / "confirmed_masks"
    conf_dir.mkdir(parents=True, exist_ok=True)
    if push_undo:
        prev = _load_session_frame_mask(sess, f_idx)
        prev_alpha = sess.birefnet_alpha_by_frame.get(f_idx)
        stack = sess.undo_stacks.setdefault(f_idx, [])
        if prev is not None:
            stack.append((prev.copy(), prev_alpha.copy() if prev_alpha is not None else None))
            if len(stack) > 12:
                stack.pop(0)
    if heal_pinholes and 0 <= f_idx < len(sess.src_frames):
        mask, filled = _heal_mask_pinholes(mask, _load_bgr(sess.src_frames[f_idx]))
        alpha = sess.birefnet_alpha_by_frame.get(f_idx)
        if filled and alpha is not None and alpha.shape == mask.shape:
            sess.birefnet_alpha_by_frame[f_idx] = np.maximum(alpha, mask.astype(np.float32))
    out_p = conf_dir / f"conf_{f_idx:05d}.png"
    save_mask(mask, out_p)
    sess.confirmed_masks[f_idx] = out_p
    sess.keyframe_source[f_idx] = source
    sess.matte_cache.clear()
    sess.comp_cache.clear()
    sess.preview_auto_cache.clear()
    sess.optical_profile_cache = None
    STORE.save_meta(sess)
    return out_p


def _heal_confirmed_keyframes(sess: SessionState, frames: List[int]) -> List[Dict[str, int]]:
    healed = []
    if not frames:
        return healed
    release_neural_models()
    try:
        for f_idx in frames:
            frame = _load_bgr(sess.src_frames[f_idx])
            mask = load_mask(sess.confirmed_masks[f_idx])
            new_mask, info = heal_keyframe_gaps(frame, mask)
            removed_px = int(info["removed_px"])
            if removed_px:
                source = sess.keyframe_source.get(f_idx, "manual")
                _save_confirmed_mask(sess, f_idx, new_mask, push_undo=True, source=source)
                alpha = sess.birefnet_alpha_by_frame.get(f_idx)
                if alpha is not None:
                    sess.birefnet_alpha_by_frame[f_idx] = np.where((mask > 0) & (new_mask == 0), 0, alpha)
            healed.append({"frame": f_idx, "removed_px": removed_px})
    finally:
        release_sam2_cache()
    return healed


def _get_bg_frame_bgr(
    sess: SessionState,
    f_idx: int,
    src_bgr: np.ndarray,
    *,
    bg_scale: float = 1.0,
    bg_offset_x: float = 0.0,
    bg_offset_y: float = 0.0,
) -> Tuple[np.ndarray, Tuple[object, ...]]:
    h, w = src_bgr.shape[:2]
    sc_r = round(float(np.clip(bg_scale, 0.5, 3.0)), 3)
    ox_r = round(float(np.clip(bg_offset_x, -0.5, 0.5)), 3)
    oy_r = round(float(np.clip(bg_offset_y, -0.5, 0.5)), 3)
    if not sess.bg_frames:
        bg_synth = cv2.GaussianBlur(src_bgr, (0, 0), 22.0)
        if abs(sc_r - 1.0) > 1e-3 or abs(ox_r) > 1e-3 or abs(oy_r) > 1e-3:
            bg_synth = transform_background_frame(bg_synth, w, h, scale=sc_r, offset_x=ox_r, offset_y=oy_r)
        return bg_synth, ("synth", h, w, sc_r, ox_r, oy_r)

    if len(sess.bg_frames) == 1:
        t_bg = 0
    else:
        mapped = int(round(f_idx * (float(sess.bg_fps or sess.fps or 30.0) / max(float(sess.fps or 30.0), 1.0))))
        t_bg = mapped % len(sess.bg_frames)

    bg_path = sess.bg_frames[t_bg]
    st = bg_path.stat()
    key = (str(bg_path), st.st_size, st.st_mtime_ns, h, w, sc_r, ox_r, oy_r)
    cached = sess.bg_cache.get(key)
    if cached is not None:
        sess.bg_cache.move_to_end(key)
        return cached, key

    bg_raw = _load_bgr(bg_path)
    bg_transformed = transform_background_frame(bg_raw, w, h, scale=sc_r, offset_x=ox_r, offset_y=oy_r)
    sess.bg_cache[key] = bg_transformed
    sess.bg_cache.move_to_end(key)
    while len(sess.bg_cache) > 8:
        sess.bg_cache.popitem(last=False)
    return bg_transformed, key


# Scene white references are sampled sparsely and blended with Gaussian weights over ~1.5 s,
# so the illuminant adaptation follows real lighting changes without frame-to-frame color flicker.
_SCENE_WHITE_STRIDE = 6
_SCENE_WHITE_HALF_WINDOW = 45


def _bg_index_for_src_frame(sess: SessionState, f_idx: int) -> int:
    if len(sess.bg_frames) <= 1:
        return 0
    mapped = int(round(f_idx * (float(sess.bg_fps or sess.fps or 30.0) / max(float(sess.fps or 30.0), 1.0))))
    return mapped % len(sess.bg_frames)


def _scene_white_sample(
    sess: SessionState,
    kind: str,
    k: int,
    bg_scale: float,
    bg_offset_x: float,
    bg_offset_y: float,
) -> Optional[np.ndarray]:
    if kind == "src":
        path = sess.src_frames[k]
        key: Tuple[object, ...] = ("src", str(path), sess.track_revision)
    else:
        path = sess.bg_frames[_bg_index_for_src_frame(sess, k)]
        key = ("bg", str(path), round(float(bg_scale), 3), round(float(bg_offset_x), 3), round(float(bg_offset_y), 3))
    if key in sess.scene_white_cache:
        return sess.scene_white_cache[key]
    white: Optional[np.ndarray] = None
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if img is not None:
        if kind == "src":
            mask = _load_session_frame_mask(sess, k)
            if mask is not None:
                mask = cv2.resize((mask > 0).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            white = estimate_scene_white_linear(img, mask)
        else:
            tw = max(16, int(sess.width or img.shape[1]) // 4)
            th = max(16, int(sess.height or img.shape[0]) // 4)
            img = transform_background_frame(img, tw, th, scale=bg_scale, offset_x=bg_offset_x, offset_y=bg_offset_y)
            white = estimate_scene_white_linear(img)
    sess.scene_white_cache[key] = white
    return white


def _smoothed_scene_whites(
    sess: SessionState,
    f_idx: int,
    bg_scale: float = 1.0,
    bg_offset_x: float = 0.0,
    bg_offset_y: float = 0.0,
) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float]]]:
    """Temporally smoothed (source scene white, new background white) in linear RGB, or None."""
    n = len(sess.src_frames)
    if n == 0:
        return None, None
    lo = max(0, f_idx - _SCENE_WHITE_HALF_WINDOW)
    hi = min(n - 1, f_idx + _SCENE_WHITE_HALF_WINDOW)
    ks = sorted(set(range((lo // _SCENE_WHITE_STRIDE) * _SCENE_WHITE_STRIDE, hi + 1, _SCENE_WHITE_STRIDE)) | {f_idx})
    ks = [k for k in ks if lo <= k <= hi]
    sigma = _SCENE_WHITE_HALF_WINDOW / 2.0

    def _blend(kind: str) -> Optional[Tuple[float, float, float]]:
        if kind == "bg" and len(sess.bg_frames) == 1:
            w = _scene_white_sample(sess, kind, 0, bg_scale, bg_offset_x, bg_offset_y)
            return None if w is None else tuple(float(x) for x in w)
        acc = np.zeros(3, dtype=np.float64)
        wsum = 0.0
        for k in ks:
            w = _scene_white_sample(sess, kind, k, bg_scale, bg_offset_x, bg_offset_y)
            if w is None:
                continue
            wt = float(np.exp(-0.5 * ((k - f_idx) / sigma) ** 2))
            acc += wt * np.log(np.maximum(w, 1e-4))
            wsum += wt
        if wsum <= 1e-6:
            return None
        out = np.exp(acc / wsum)
        return tuple(float(x) for x in out)

    src_w = _blend("src")
    # Without a new background the backdrop is the blurred source itself: same illuminant.
    bg_w = _blend("bg") if sess.bg_frames else src_w
    return src_w, bg_w


def _camera_sample(
    sess: SessionState, k: int, bg_scale: float, bg_offset_x: float, bg_offset_y: float,
) -> Optional[Tuple[float, float]]:
    """(blur sigma, grain std) measured at full resolution on source frame k vs its background."""
    if not sess.bg_frames:
        return None
    key: Tuple[object, ...] = ("cam", str(sess.src_frames[k]), sess.track_revision,
                               str(sess.bg_frames[_bg_index_for_src_frame(sess, k)]),
                               round(float(bg_scale), 3), round(float(bg_offset_x), 3), round(float(bg_offset_y), 3))
    if key in sess.scene_white_cache:
        return sess.scene_white_cache[key]
    out: Optional[Tuple[float, float]] = None
    mask = _load_session_frame_mask(sess, k)
    src = cv2.imread(str(sess.src_frames[k]))
    bg_raw = cv2.imread(str(sess.bg_frames[_bg_index_for_src_frame(sess, k)]))
    if mask is not None and src is not None and bg_raw is not None:
        h, w = src.shape[:2]
        bg = transform_background_frame(bg_raw, w, h, scale=bg_scale, offset_x=bg_offset_x, offset_y=bg_offset_y)
        alpha = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 1.2)
        scr = detect_emissive_screen_mask(src, (alpha > 0.15).astype(np.uint8))
        cam = camera_match_params(src, alpha, bg, scr)
        if cam is not None:
            out = (float(cam["sigma"]), float(cam["grain_std"]))
    sess.scene_white_cache[key] = out
    return out


def _smoothed_camera_match(
    sess: SessionState, f_idx: int, bg_scale: float = 1.0, bg_offset_x: float = 0.0, bg_offset_y: float = 0.0,
) -> Optional[Tuple[float, float]]:
    """Gaussian-blended (sigma, grain) over ~1.5 s so subject softness/grain never flicker."""
    n = len(sess.src_frames)
    if n == 0 or not sess.bg_frames:
        return None
    lo = max(0, f_idx - _SCENE_WHITE_HALF_WINDOW)
    hi = min(n - 1, f_idx + _SCENE_WHITE_HALF_WINDOW)
    ks = [k for k in sorted(set(range((lo // _SCENE_WHITE_STRIDE) * _SCENE_WHITE_STRIDE, hi + 1, _SCENE_WHITE_STRIDE)) | {f_idx}) if lo <= k <= hi]
    sigma_w = _SCENE_WHITE_HALF_WINDOW / 2.0
    acc = np.zeros(2, dtype=np.float64)
    wsum = 0.0
    for k in ks:
        v = _camera_sample(sess, k, bg_scale, bg_offset_x, bg_offset_y)
        if v is None:
            continue
        wt = float(np.exp(-0.5 * ((k - f_idx) / sigma_w) ** 2))
        acc += wt * np.asarray(v, dtype=np.float64)
        wsum += wt
    if wsum <= 1e-6:
        return None
    out = acc / wsum
    return (round(float(out[0]), 3), round(float(out[1]), 3))


def _ensure_preview_frame_matte(
    sess: SessionState,
    f_idx: int,
    src_bgr: np.ndarray,
    req: PreviewReq,
) -> Tuple[np.ndarray, Optional[np.ndarray], bool]:
    """
    Resolve mask & optional soft alpha for Live Preview on ANY video frame.
    Confirmed/tracked frames return `(mask, soft_alpha, False)`.
    Unconfirmed frames auto-segment on demand from the nearest confirmed keyframe
    so frame scrubbing and sliders work seamlessly across the entire timeline.
    """
    tracked_path = _current_tracked_mask_path(sess, f_idx)
    if tracked_path is not None and req.matting_engine in ("birefnet", "matanyone2", "vitmatte"):
        cache_key = ("tracked", f_idx, sess.track_revision, tracked_path.stat().st_mtime_ns, req.matting_engine)
        cached = sess.preview_auto_cache.get(cache_key)
        if cached is None:
            mask = load_mask(tracked_path)
            engine = "birefnet" if req.matting_engine == "birefnet" else "vitmatte"
            cached = (mask, matte_single_frame(src_bgr, mask, engine=engine))
            sess.preview_auto_cache[cache_key] = cached
        sess.preview_auto_cache.move_to_end(cache_key)
        while len(sess.preview_auto_cache) > 24:
            sess.preview_auto_cache.popitem(last=False)
        return cached[0], cached[1], False

    existing = _load_session_frame_mask(sess, f_idx)
    if existing is not None:
        soft_a = sess.birefnet_alpha_by_frame.get(f_idx) if f_idx in sess.confirmed_masks else None
        return existing, soft_a, False

    valid_conf = [k for k, p in sess.confirmed_masks.items() if p.is_file()]
    if not valid_conf:
        raise HTTPException(
            status_code=400,
            detail="Chưa có vùng chọn nào. Hãy bấm '🎯 AI Toàn diện' hoặc '⬜ Khoanh vùng' trên Bước 1 trước.",
        )

    engine_label = _resolve_engine_label(req.matting_engine)
    use_ai = legacy_app._is_ai_engine(engine_label)
    cache_key = (f_idx, bool(use_ai))
    if cache_key in sess.preview_auto_cache:
        sess.preview_auto_cache.move_to_end(cache_key)
        cm, ca = sess.preview_auto_cache[cache_key]
        return cm, ca, True

    ref_idx = min(valid_conf, key=lambda k: abs(k - f_idx))
    ref_mask = load_mask(sess.confirmed_masks[ref_idx])
    if not use_ai:
        sess.preview_auto_cache[cache_key] = (ref_mask, None)
        sess.preview_auto_cache.move_to_end(cache_key)
        while len(sess.preview_auto_cache) > 24:
            sess.preview_auto_cache.popitem(last=False)
        return ref_mask, None, True

    h, w = src_bgr.shape[:2]
    ref_area = max(1, int(np.sum(ref_mask > 0)))
    biref_alpha = run_birefnet_matting(src_bgr, max_size=768)
    biref_area = int(np.sum(biref_alpha >= 0.45))

    # Disambiguate extra detections against nearest confirmed frame appearance & location
    if biref_area > 1.8 * ref_area and ref_idx < len(sess.src_frames) and np.any(ref_mask > 0):
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats((biref_alpha >= 0.35).astype(np.uint8), connectivity=8)
        if n_cc > 2:
            ref_bgr = _load_bgr(sess.src_frames[ref_idx])
            if ref_bgr.shape[:2] != (h, w):
                ref_bgr = cv2.resize(ref_bgr, (w, h), interpolation=cv2.INTER_AREA)
            ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            cur_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            ref_med = np.median(ref_lab[ref_mask > 0], axis=0)
            ry, rx = np.mean(np.where(ref_mask > 0), axis=1)

            scored: List[Tuple[float, int, int]] = []
            min_comp = max(64, int(ref_area * 0.04))
            for cid in range(1, n_cc):
                c_area = int(stats[cid, cv2.CC_STAT_AREA])
                if c_area < min_comp:
                    continue
                comp = labels == cid
                c_med = np.median(cur_lab[comp], axis=0)
                col_dist = float(np.linalg.norm(c_med - ref_med))
                cy, cx = np.mean(np.where(comp), axis=1)
                sp_dist = float(np.hypot((cy - ry) / max(h, 1), (cx - rx) / max(w, 1)) * 100.0)
                scored.append((col_dist + 0.15 * sp_dist, cid, c_area))

            if scored:
                scored.sort(key=lambda item: item[0])
                best_score = scored[0][0]
                keep_ids = [
                    cid
                    for (sc, cid, c_area) in scored
                    if cid == scored[0][1] or (c_area >= ref_area * 0.25 and sc <= best_score * 1.35 + 8.0)
                ]
                keep_u8 = np.isin(labels, keep_ids).astype(np.uint8)
                gate = cv2.dilate(keep_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(np.float32)
                gate = cv2.GaussianBlur(gate, (7, 7), 0)
                biref_alpha = np.clip(biref_alpha * gate, 0.0, 1.0).astype(np.float32)

    if int(np.sum(biref_alpha >= 0.45)) < max(64, int(0.15 * ref_area)):
        try:
            _, u_alpha = auto_cut_universal_hybrid(src_bgr, max_size=768, prefer_best_checkpoint=True)
            if int(np.sum(u_alpha >= 0.45)) >= max(64, int(0.15 * ref_area)):
                biref_alpha = u_alpha
            else:
                biref_alpha = ref_mask.astype(np.float32)
        except Exception:
            biref_alpha = ref_mask.astype(np.float32)

    alpha_f = np.clip(biref_alpha.astype(np.float32), 0.0, 1.0)
    mask_u8 = (alpha_f >= 0.5).astype(np.uint8)
    sess.preview_auto_cache[cache_key] = (mask_u8, alpha_f)
    sess.preview_auto_cache.move_to_end(cache_key)
    while len(sess.preview_auto_cache) > 24:
        sess.preview_auto_cache.popitem(last=False)
    return mask_u8, alpha_f, True


def _get_matte_and_fg(
    sess: SessionState,
    f_idx: int,
    src_bgr: np.ndarray,
    req: PreviewReq,
) -> Tuple[np.ndarray, np.ndarray, Tuple[object, ...], bool]:
    h, w = src_bgr.shape[:2]
    engine_label = _resolve_engine_label(req.matting_engine)
    mask, soft_alpha, auto_tracked = _ensure_preview_frame_matte(sess, f_idx, src_bgr, req)

    if auto_tracked:
        m_sig: Tuple[object, ...] = ("auto", f_idx, bool(legacy_app._is_ai_engine(engine_label)))
    else:
        tracked_path = _current_tracked_mask_path(sess, f_idx)
        mask_path = (
            tracked_path if soft_alpha is not None and tracked_path is not None
            else sess.confirmed_masks.get(f_idx) or tracked_path
        )
        m_sig = (
            (str(mask_path), mask_path.stat().st_mtime_ns, sess.track_revision)
            if mask_path and mask_path.is_file() else (f_idx, sess.track_revision)
        )

    biref_sig = hashlib.sha1(soft_alpha[:16, :16].tobytes()).hexdigest() if soft_alpha is not None else "none"

    m_key = (
        f_idx,
        m_sig,
        biref_sig,
        engine_label,
        bool(req.use_pymatting_fg),
        bool(req.pass2_legacy),
        int(req.trimap_radius),
        int(req.guided_radius),
        round(float(req.decont_strength), 3),
        bool(req.despill_green),
        round(float(req.erode_dilate), 2),
        round(float(req.edge_preserve), 3),
        round(float(req.edge_blur_match), 2),
    )
    cached = sess.matte_cache.get(m_key)
    if cached is not None:
        sess.matte_cache.move_to_end(m_key)
        return cached[0], cached[1], m_key, auto_tracked

    needs_edge_refine = (
        float(req.edge_preserve) > 0.01
        or int(req.guided_radius) > 0
        or abs(float(req.erode_dilate)) >= 0.05
        or float(req.edge_blur_match) > 0.05
    )

    if (
        soft_alpha is not None
        and soft_alpha.shape == (h, w)
        and (
            req.matting_engine in ("birefnet", "matanyone2")
            or (req.matting_engine == "vitmatte" and _current_tracked_mask_path(sess, f_idx) is not None)
        )
    ):
        alpha = (
            refine_alpha_edge_controls(
                src_bgr,
                soft_alpha,
                erode_dilate=float(req.erode_dilate),
                guided_radius=int(req.guided_radius),
                trimap_radius=int(req.trimap_radius),
                edge_preserve=float(req.edge_preserve),
                edge_feather=float(req.edge_blur_match),
            )
            if needs_edge_refine
            else np.clip(soft_alpha.astype(np.float32), 0.0, 1.0)
        )
        effective_despill = bool(req.despill_green) or (
            float(req.decont_strength) > 0.05 and is_green_screen_scene(src_bgr, alpha)
        )
        fg_clean = (
            estimate_foreground_pymatting(
                src_bgr,
                alpha,
                strength=float(req.decont_strength),
                despill_green=effective_despill,
                fast_preview=True,
            )
            if req.use_pymatting_fg
            else src_bgr
        )
    else:
        mcfg = legacy_app._resolve_matting_cfg(
            engine_label,
            int(req.trimap_radius),
            int(req.guided_radius),
            float(req.decont_strength),
            bool(req.despill_green),
            0,
            bool(req.use_pymatting_fg),
            bool(req.pass2_legacy),
        )
        mres = extract_pixel_accurate_matte(src_bgr, mask, mcfg)
        alpha = (
            refine_alpha_edge_controls(
                src_bgr,
                mres.alpha,
                erode_dilate=float(req.erode_dilate),
                guided_radius=int(req.guided_radius),
                trimap_radius=int(req.trimap_radius),
                edge_preserve=float(req.edge_preserve),
                edge_feather=float(req.edge_blur_match),
            )
            if needs_edge_refine
            else mres.alpha
        )
        effective_despill = bool(req.despill_green) or (
            float(req.decont_strength) > 0.05 and is_green_screen_scene(src_bgr, alpha)
        )
        alpha_shifted = needs_edge_refine or (effective_despill and not req.despill_green)
        if req.use_pymatting_fg and alpha_shifted:
            fg_clean = estimate_foreground_pymatting(
                src_bgr,
                alpha,
                strength=float(req.decont_strength),
                despill_green=effective_despill,
                fast_preview=True,
            )
        else:
            fg_clean = mres.fg_clean_bgr

    sess.matte_cache[m_key] = (fg_clean, alpha)
    sess.matte_cache.move_to_end(m_key)
    while len(sess.matte_cache) > 4:
        sess.matte_cache.popitem(last=False)
    return fg_clean, alpha, m_key, auto_tracked


def _compute_preview_bundle(sess: SessionState, req: PreviewReq) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    if not sess.src_frames:
        raise HTTPException(status_code=400, detail="Chưa tải video/ảnh gốc lên phiên.")
    f_idx = int(np.clip(req.frame_idx, 0, len(sess.src_frames) - 1))
    src_bgr = _load_bgr(sess.src_frames[f_idx])
    bg_bgr, bg_sig = _get_bg_frame_bgr(
        sess,
        f_idx,
        src_bgr,
        bg_scale=float(req.bg_scale),
        bg_offset_x=float(req.bg_offset_x),
        bg_offset_y=float(req.bg_offset_y),
    )
    fg_clean, alpha, m_key, auto_tracked = _get_matte_and_fg(sess, f_idx, src_bgr, req)
    scene_src_w, scene_bg_w = _smoothed_scene_whites(
        sess, f_idx, float(req.bg_scale), float(req.bg_offset_x), float(req.bg_offset_y)
    )
    scene_cam = (
        _smoothed_camera_match(sess, f_idx, float(req.bg_scale), float(req.bg_offset_x), float(req.bg_offset_y))
        if (float(req.sharpness_match) > 1e-3 or float(req.grain_match) > 1e-4) else None
    )

    comp_key = (
        m_key,
        bg_sig,
        tuple(round(x, 4) for x in scene_src_w) if scene_src_w else None,
        tuple(round(x, 4) for x in scene_bg_w) if scene_bg_w else None,
        scene_cam,
        round(float(req.ambient_color_strength), 3),
        round(float(req.directional_light_strength), 3),
        round(float(req.black_point_match), 3),
        int(req.light_wrap_radius),
        round(float(req.light_wrap_strength), 3),
        bool(req.protect_screen),
        round(float(req.screen_glare), 3),
        round(float(req.grain_match), 3),
        round(float(req.bg_defocus), 2),
        bool(req.clean_ai_ghost),
        bool(req.linear_compositing),
        round(float(req.edge_blur_match), 2),
        bool(req.pass2_legacy),
        round(float(req.bg_match_source), 3),
        round(float(req.bg_brightness), 3),
        round(float(req.bg_contrast), 3),
        round(float(req.bg_saturation), 3),
        round(float(req.bg_temperature), 3),
        round(float(req.bg_tint), 3),
        round(float(req.unified_harmonize), 3),
        round(float(req.contour_relight), 3),
        int(req.contour_relight_radius),
        round(float(req.sharpness_match), 3),
    )
    cached = sess.comp_cache.get(comp_key)
    if cached is not None:
        sess.comp_cache.move_to_end(comp_key)
        return cached

    engine_label = _resolve_engine_label(req.matting_engine)
    ai_on = legacy_app._is_ai_engine(engine_label)
    rcfg = RelightConfig(
        ambient_color_strength=float(req.ambient_color_strength),
        directional_light_strength=float(req.directional_light_strength),
        light_wrap_Radius=int(req.light_wrap_radius),
        light_wrap_strength=float(req.light_wrap_strength),
        protect_emissive_screen=bool(req.protect_screen),
        screen_glare_opacity=float(req.screen_glare),
        grain_match=float(req.grain_match),
        bg_defocus_sigma=float(req.bg_defocus),
        clean_ai_ghost=bool(req.clean_ai_ghost),
        pass3_aa_and_restore=bool(req.pass2_legacy) if ai_on else True,
        linear_compositing=bool(req.linear_compositing),
        edge_blur_match=float(req.edge_blur_match),
        black_point_match=float(req.black_point_match),
        bg_match_source_strength=float(req.bg_match_source),
        bg_brightness=float(req.bg_brightness),
        bg_contrast=float(req.bg_contrast),
        bg_saturation=float(req.bg_saturation),
        bg_temperature=float(req.bg_temperature),
        bg_tint=float(req.bg_tint),
        unified_harmonize_strength=float(req.unified_harmonize),
        contour_relight_strength=float(req.contour_relight),
        contour_relight_radius=int(req.contour_relight_radius),
        sharpness_match_strength=float(req.sharpness_match),
        scene_src_white_rgb=scene_src_w,
        scene_bg_white_rgb=scene_bg_w,
        scene_whites_fixed=True,
        scene_camera_match=scene_cam,
    )
    scr_mask = (
        detect_emissive_screen_mask(fg_clean, (alpha > 0.15).astype(np.uint8))
        if req.protect_screen
        else np.zeros(src_bgr.shape[:2], dtype=np.uint8)
    )
    comp_bgr = composite_with_relighting(
        fg_clean_bgr=fg_clean,
        alpha=alpha,
        new_bg_bgr=bg_bgr,
        src_full_bgr=src_bgr,
        screen_mask=scr_mask,
        cfg=rcfg,
        frame_idx=f_idx,
    )
    bundle = (
        cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(fg_clean, cv2.COLOR_BGR2RGB),
        alpha,
        scr_mask,
        bool(auto_tracked),
    )
    sess.comp_cache[comp_key] = bundle
    sess.comp_cache.move_to_end(comp_key)
    while len(sess.comp_cache) > 6:
        sess.comp_cache.popitem(last=False)
    return bundle


def _matte_with_vram_fallback(run_fn, requested_size: int, on_step_down):
    effective_size = requested_size if requested_size > 0 else 10**9
    sizes = [requested_size] + [size for size in (1080, 720, 480) if size < effective_size]
    for size, next_size in zip(sizes, sizes[1:]):
        try:
            return run_fn(size), size
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise

        # Leave the exception handler before freeing VRAM so its traceback releases failed tensors.
        release_neural_models()
        clear_vram()
        on_step_down(size, next_size)

    return run_fn(sizes[-1]), sizes[-1]


def _run_render_job(sess: SessionState, job_id: str, req: RenderReq) -> None:
    with _heavy_job():
        job = sess.jobs[job_id]
        # Keep the exact settings of every export so a defect in a delivered video can be reproduced.
        try:
            params = req.model_dump() if hasattr(req, "model_dump") else req.dict()
            job["params"] = params
            (sess.work_dir / f"render_params_{job_id}.json").write_text(
                json.dumps(params, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        except Exception:
            pass
        try:
            with sess.lock:
                src_frames = list(sess.src_frames)
                bg_frames = list(sess.bg_frames)
                confirmed = {int(k): load_mask(v) for k, v in sess.confirmed_masks.items() if v.is_file()}
                src_fps = float(sess.fps or 30.0)
                bg_fps = float(sess.bg_fps or src_fps)
                w, h = int(sess.width), int(sess.height)
                src_media = sess.src_media
                bg_media = sess.bg_media
                tracked_paths = list(sess.tracked_masks)
                track_stale = bool(sess.track_stale_frames)
                work = sess.work_dir
                # Free preview RAM caches before heavy MatAnyone 2 / GPU render so virtual memory stays lean
                sess.matte_cache.clear()
                sess.bg_cache.clear()
                sess.comp_cache.clear()
                sess.preview_auto_cache.clear()
            import gc
            gc.collect()
            clear_vram()

            n_src = len(src_frames)
            if n_src == 0:
                raise RuntimeError("Không có khung hình nguồn để xuất.")

            engine_label = _resolve_engine_label(req.matting_engine)
            ai_on = legacy_app._is_ai_engine(engine_label)

            job.update(progress=0.05, message="Đang khởi tạo keyframe tách nền...")
            if not confirmed:
                bgr0 = _load_bgr(src_frames[0])
                alpha0 = run_birefnet_matting(bgr0, max_size=1024)
                m0 = (alpha0 >= 0.45).astype(np.uint8)
                sess.birefnet_alpha_by_frame[0] = alpha0
                p0 = _save_confirmed_mask(sess, 0, m0, push_undo=False)
                confirmed[0] = load_mask(p0)

            if n_src > 1 and (track_stale or len(tracked_paths) != n_src or not all(p.is_file() for p in tracked_paths)):
                job.update(progress=0.08, message="Đang chạy SAM 2.1 theo các keyframe...")
                result = track_with_keyframes(work / "src_frames", work / "tracked_masks", confirmed,
                    existing={i: p for i, p in enumerate(tracked_paths) if p.is_file()},
                    progress_cb=lambda frac, msg: job.update(progress=0.08 + 0.20 * float(frac), message=msg))
                with sess.lock:
                    for idx, mask in result.auto_keyframes.items():
                        _save_confirmed_mask(sess, idx, mask, push_undo=False, source="auto")
                        confirmed[idx] = mask
                    sess.tracked_masks = [result.mask_paths[i] for i in range(n_src)]
                    sess.track_flags = result.flags
                    sess.track_stale_frames.clear()
                    STORE.save_meta(sess)
                    tracked_paths = list(sess.tracked_masks)

            # Self-check before matting: no keyframe or tracked mask may carry speckle pinholes into the video.
            if n_src > 1 and len(tracked_paths) == n_src:
                job.update(progress=0.27, message="Đang tự kiểm lỗ thủng trong keyframe và mask...")
                with sess.lock:
                    kf_fixed = _heal_keyframe_pinholes(sess)
                    for idx in kf_fixed:
                        if idx in confirmed and idx in sess.confirmed_masks:
                            confirmed[idx] = load_mask(sess.confirmed_masks[idx])
                trk_fixed = _heal_tracked_pinholes(src_frames, tracked_paths)
                job["pinhole_report"] = {"keyframes": sorted(kf_fixed), "tracked_frames": sorted(trk_fixed),
                                         "px": int(sum(kf_fixed.values()) + sum(trk_fixed.values()))}

            requested_size = int(req.matanyone_max_size)

            def _on_matanyone_step_down(a: int, b: int) -> None:
                job.update(message=f"VRAM không đủ cho {a}p, tự hạ xuống {b}p để không tràn sang RAM máy...")

            def _render_video_alpha(keyframes: Dict[int, np.ndarray], progress_cb=None) -> List[Path]:
                output_dir = work / "matanyone2_alpha"

                def _run_matte(size: int) -> List[Path]:
                    if USE_MATTE_ENGINE_V2:
                        return guided_video_matte(
                            src_frames, tracked_paths, keyframes, output_dir,
                            max_internal_size=size, progress_cb=progress_cb)
                    return [Path(p) for p in run_matanyone2_video(
                        src_frames, keyframes, output_dir,
                        max_internal_size=size, progress_cb=progress_cb)]

                alpha_paths, used_size = _matte_with_vram_fallback(
                    _run_matte, requested_size, _on_matanyone_step_down)
                job["matanyone_size_used"] = used_size

                for alpha_path, mask_path in zip(alpha_paths, tracked_paths, strict=True):
                    alpha = load_alpha(alpha_path)
                    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    if mask is None:
                        raise FileNotFoundError(f"Mask not found: {mask_path}")
                    corrected = cap_alpha_to_tracked_mask(apply_tracked_foreground_floor(alpha, mask), mask)
                    if not np.array_equal(corrected, alpha):
                        encoded = np.rint(corrected * 255).astype(np.uint8)
                        if not cv2.imwrite(str(alpha_path), encoded, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                            raise OSError(f"Cannot write alpha: {alpha_path}")
                return alpha_paths

            if n_src > 1 and req.matting_engine == "matanyone2":
                job.update(progress=0.28, message="Đang chạy MatAnyone 2 GPU Video Matting...")
                _ma_progress = lambda done, tot: job.update(
                    progress=0.28 + 0.17 * (done / max(tot, 1)),
                    message=f"MatAnyone 2 GPU: {done}/{tot} frames...")
                alpha_or_mask_paths = _render_video_alpha(confirmed, progress_cb=_ma_progress)
                is_alpha_stream = True
            elif n_src == 1:
                alpha_or_mask_paths = [sess.confirmed_masks[next(iter(sess.confirmed_masks))]]
                is_alpha_stream = False
            else:
                alpha_or_mask_paths = tracked_paths
                is_alpha_stream = False

            # Stratified Multi-Model QA Audit & Closed-Loop Auto-Healing (catches entering 2nd hands & dropouts!)
            qa_report: Optional[Dict[str, Any]] = None
            if n_src > 2 and bool(req.auto_qa_heal):
                def _repropagate_healed(healed_kfs: Dict[int, np.ndarray]) -> None:
                    nonlocal tracked_paths
                    if not healed_kfs:
                        return
                    merged_kfs = {**healed_kfs, **confirmed}
                    result = track_with_keyframes(work / "src_frames", work / "tracked_masks", merged_kfs,
                        existing={i: p for i, p in enumerate(tracked_paths)}, auto_detect_new=False,
                        changed=set(healed_kfs))
                    tracked_paths = [result.mask_paths[i] for i in range(n_src)]
                    if is_alpha_stream and healed_kfs:
                        alpha_or_mask_paths[:] = _render_video_alpha(merged_kfs)
                    else:
                        alpha_or_mask_paths[:] = tracked_paths
                    with sess.lock:
                        sess.tracked_masks = list(tracked_paths)
                        sess.track_flags.update(result.flags)
                        sess.matte_cache.clear()
                        sess.comp_cache.clear()
                        sess.preview_auto_cache.clear()
                        STORE.save_meta(sess)

                dynamic_max_samples = min(44, max(20, n_src // 24))
                qa_report = audit_and_heal_video_mattes(
                    src_frames,
                    alpha_or_mask_paths,
                    is_alpha_stream=is_alpha_stream,
                    sample_ratio=float(np.clip(req.qa_sample_pct, 0.05, 0.25)),
                    min_samples=min(4, n_src),
                    max_samples=dynamic_max_samples,
                    use_birefnet_crosscheck=ai_on,
                    heal_repropagate_cb=_repropagate_healed,
                    progress_cb=lambda frac, msg: job.update(
                        progress=0.45 + 0.05 * float(frac),
                        message=msg,
                    ),
                    confirmed_frame_indices=set(confirmed.keys()),
                    tracked_mask_paths=list(tracked_paths),
                )
                job["qa_report"] = qa_report

            # Camera tracking if requested and multiple frames exist
            cam_transforms = None
            v2v_transforms = None
            if bg_frames and n_src > 1:
                if "Camera Motion Lock" in req.tracking_mode:
                    job.update(progress=0.46, message="Đang trích xuất chuyển động Camera gốc...")
                    cam_transforms = smooth_transforms(estimate_source_camera_trajectory(src_frames, alpha_or_mask_paths))
                elif "Flow V2V" in req.tracking_mode and len(bg_frames) >= n_src:
                    job.update(progress=0.46, message="Đang đồng bộ không gian Flow V2V...")
                    v2v_transforms = smooth_transforms(
                        [
                            # The subject mask marks the region to ignore on both frames (same mask
                            # for source and V2V background, as in the original app.py pipeline).
                            estimate_pair_similarity(
                                _load_bgr(src_frames[t]),
                                _load_bgr(bg_frames[t % len(bg_frames)]),
                                (m_t := load_mask(alpha_or_mask_paths[t])),
                                m_t,
                            )
                            for t in range(n_src)
                        ]
                    )

            # Sequential temporal alpha stabilization
            job.update(progress=0.50, message="Đang ổn định Alpha Matte theo thời gian...")
            mcfg = legacy_app._resolve_matting_cfg(
                engine_label,
                int(req.trimap_radius),
                int(req.guided_radius),
                float(req.decont_strength),
                bool(req.despill_green),
                0,
                bool(req.use_pymatting_fg),
                bool(req.pass2_legacy),
            )
            rcfg = RelightConfig(
                ambient_color_strength=float(req.ambient_color_strength),
                directional_light_strength=float(req.directional_light_strength),
                light_wrap_Radius=int(req.light_wrap_radius),
                light_wrap_strength=float(req.light_wrap_strength),
                protect_emissive_screen=bool(req.protect_screen),
                screen_glare_opacity=float(req.screen_glare),
                grain_match=float(req.grain_match),
                bg_defocus_sigma=float(req.bg_defocus),
                clean_ai_ghost=bool(req.clean_ai_ghost),
                pass3_aa_and_restore=bool(req.pass2_legacy) if ai_on else True,
                linear_compositing=bool(req.linear_compositing),
                edge_blur_match=float(req.edge_blur_match),
                black_point_match=float(req.black_point_match),
                bg_match_source_strength=float(req.bg_match_source),
                bg_brightness=float(req.bg_brightness),
                bg_contrast=float(req.bg_contrast),
                bg_saturation=float(req.bg_saturation),
                bg_temperature=float(req.bg_temperature),
                bg_tint=float(req.bg_tint),
                unified_harmonize_strength=float(req.unified_harmonize),
                contour_relight_strength=float(req.contour_relight),
                contour_relight_radius=int(req.contour_relight_radius),
                sharpness_match_strength=float(req.sharpness_match),
            )

            job.update(progress=0.52, message="Đang bóc màu viền GPU, ghép ánh sáng 3D & nén NVENC H.264...")
            fallback_mark = len(_relight_mod.CUDA_FALLBACK_LOG)
            audio_src = (
                src_media
                if (req.audio_choice == "source" and not sess.src_is_image)
                else (bg_media if (req.audio_choice == "background" and not sess.bg_is_image) else None)
            )
            out_mp4 = work / "AGY_TachNen_Final.mp4"

            # Detect green-screen backdrop ONCE on representative keyframes instead of repeating per frame
            # (saves ~23 seconds on a 1,000-frame video!).
            scene_is_green = bool(req.despill_green)
            if not scene_is_green and float(req.decont_strength) > 0.05:
                probe_ids = sorted({0, n_src // 2})
                for pid in probe_ids:
                    p_bgr = _load_bgr(src_frames[pid])
                    p_alp = (
                        load_alpha(alpha_or_mask_paths[pid])
                        if is_alpha_stream
                        else load_mask(alpha_or_mask_paths[pid]).astype(np.float32)
                    )
                    if is_green_screen_scene(p_bgr, p_alp):
                        scene_is_green = True
                        break

            # Temporally smoothed scene illuminants (source scene white & new background white) per frame
            scene_whites_by_frame = [
                _smoothed_scene_whites(sess, t, float(req.bg_scale), float(req.bg_offset_x), float(req.bg_offset_y))
                for t in range(n_src)
            ]
            scene_cam_by_frame = (
                [_smoothed_camera_match(sess, t, float(req.bg_scale), float(req.bg_offset_x), float(req.bg_offset_y))
                 for t in range(n_src)]
                if (float(req.sharpness_match) > 1e-3 or float(req.grain_match) > 1e-4) else [None] * n_src
            )

            # Cache static single-image BG once so zero redundant disk reads/warps happen across frames
            static_bg_transformed: Optional[np.ndarray] = None
            if len(bg_frames) == 1:
                static_bg_transformed = transform_background_frame(
                    _load_bgr(bg_frames[0]),
                    w,
                    h,
                    scale=float(req.bg_scale),
                    offset_x=float(req.bg_offset_x),
                    offset_y=float(req.bg_offset_y),
                )

            def _render_frame(
                t: int,
                src_bgr: np.ndarray,
                alpha_t: np.ndarray,
                fg_clean_opt: Optional[np.ndarray],
            ) -> np.ndarray:
                fg_clean = fg_clean_opt
                if fg_clean is None:
                    fg_clean = (
                        estimate_foreground_pymatting(
                            src_bgr,
                            alpha_t,
                            strength=float(req.decont_strength),
                            despill_green=scene_is_green,
                        )
                        if req.use_pymatting_fg
                        else src_bgr
                    )

                if not bg_frames:
                    bg_bgr = cv2.GaussianBlur(src_bgr, (0, 0), 22.0)
                    if abs(float(req.bg_scale) - 1.0) > 1e-3 or abs(float(req.bg_offset_x)) > 1e-3 or abs(float(req.bg_offset_y)) > 1e-3:
                        bg_bgr = transform_background_frame(
                            bg_bgr,
                            w,
                            h,
                            scale=float(req.bg_scale),
                            offset_x=float(req.bg_offset_x),
                            offset_y=float(req.bg_offset_y),
                        )
                else:
                    if static_bg_transformed is not None:
                        bg_bgr = static_bg_transformed
                    else:
                        mapped = int(round(t * (bg_fps / max(src_fps, 1.0))))
                        t_bg = mapped % len(bg_frames)
                        bg_bgr = transform_background_frame(
                            _load_bgr(bg_frames[t_bg]),
                            w,
                            h,
                            scale=float(req.bg_scale),
                            offset_x=float(req.bg_offset_x),
                            offset_y=float(req.bg_offset_y),
                        )
                    if cam_transforms is not None and t < len(cam_transforms):
                        bg_bgr = warp_bg_with_camera_motion(bg_bgr, cam_transforms[t], (w, h))
                    elif v2v_transforms is not None and t < len(v2v_transforms):
                        bg_bgr, _ = warp_ai_frame(bg_bgr, v2v_transforms[t].to_matrix(), (w, h))

                scene_src_w, scene_bg_w = scene_whites_by_frame[t] if t < len(scene_whites_by_frame) else (None, None)
                return composite_with_relighting(
                    fg_clean_bgr=fg_clean,
                    alpha=alpha_t,
                    new_bg_bgr=bg_bgr,
                    src_full_bgr=src_bgr,
                    cfg=dataclass_replace(
                        rcfg,
                        scene_src_white_rgb=scene_src_w,
                        scene_bg_white_rgb=scene_bg_w,
                        scene_whites_fixed=True,
                        scene_camera_match=scene_cam_by_frame[t] if t < len(scene_cam_by_frame) else None,
                    ),
                    frame_idx=t,
                )

            # Keep worker count balanced (4 threads) to avoid OpenCV/CUDA oversubscription while keeping GPU saturated
            workers = 4 if torch.cuda.is_available() else min(8, max(4, os.cpu_count() or 4))
            max_in_flight = workers * 2
            in_flight: deque = deque()
            written_count = 0
            prev_alpha = None
            prev_src = None

            def _load_src_and_matte(idx_t: int) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
                sb = _load_bgr(src_frames[idx_t])
                if is_alpha_stream:
                    return sb, load_alpha(alpha_or_mask_paths[idx_t]), None
                if idx_t in sess.birefnet_alpha_by_frame and req.matting_engine in ("birefnet", "matanyone2"):
                    return sb, sess.birefnet_alpha_by_frame[idx_t], None
                return sb, None, load_mask(alpha_or_mask_paths[idx_t])

            with (
                VideoPipeEncoder(out_mp4, w, h, fps=src_fps, audio_source_path=audio_src, prefer_nvenc=True) as enc,
                ThreadPoolExecutor(max_workers=2) as io_ex,
                ThreadPoolExecutor(max_workers=workers) as ex,
            ):
                prefetch_io: deque = deque()
                for pre_t in range(min(4, n_src)):
                    prefetch_io.append(io_ex.submit(_load_src_and_matte, pre_t))
                next_io_t = min(4, n_src)

                for t in range(n_src):
                    src_bgr, loaded_alpha, loaded_mask = prefetch_io.popleft().result()
                    if next_io_t < n_src:
                        prefetch_io.append(io_ex.submit(_load_src_and_matte, next_io_t))
                        next_io_t += 1

                    raw_fg_opt: Optional[np.ndarray] = None
                    if loaded_alpha is not None:
                        alpha_t = loaded_alpha
                    else:
                        assert loaded_mask is not None
                        mres = extract_pixel_accurate_matte(src_bgr, loaded_mask, mcfg)
                        alpha_t = mres.alpha
                        raw_fg_opt = mres.fg_clean_bgr

                    needs_edge_refine = (
                        float(req.edge_preserve) > 0.01
                        or int(req.guided_radius) > 0
                        or abs(float(req.erode_dilate)) >= 0.05
                        or float(req.edge_blur_match) > 0.05
                    )
                    if needs_edge_refine:
                        alpha_t = refine_alpha_edge_controls(
                            src_bgr,
                            alpha_t,
                            erode_dilate=float(req.erode_dilate),
                            guided_radius=int(req.guided_radius),
                            trimap_radius=int(req.trimap_radius),
                            edge_preserve=float(req.edge_preserve),
                            edge_feather=float(req.edge_blur_match),
                        )
                    if raw_fg_opt is not None and (needs_edge_refine or (scene_is_green and not req.despill_green)):
                        raw_fg_opt = None

                    alpha_stable = alpha_t if is_alpha_stream else stabilize_alpha_temporal(
                        alpha_t,
                        prev_alpha,
                        src_bgr,
                        prev_src,
                        temporal_weight=0.35,
                    )
                    prev_alpha = alpha_stable
                    prev_src = src_bgr

                    in_flight.append(ex.submit(_render_frame, t, src_bgr, alpha_stable, raw_fg_opt))
                    if len(in_flight) >= max_in_flight:
                        enc.write(in_flight.popleft().result())
                        written_count += 1
                        if written_count % 8 == 0:
                            job.update(
                                progress=0.52 + 0.43 * (written_count / max(n_src, 1)),
                                message=f"Đang xử lý & xuất video GPU: {written_count}/{n_src} frames...",
                            )

                while in_flight:
                    enc.write(in_flight.popleft().result())
                    written_count += 1
                    if written_count % 8 == 0 or written_count == n_src:
                        job.update(
                            progress=0.52 + 0.43 * (written_count / max(n_src, 1)),
                            message=f"Đang xử lý & xuất video GPU: {written_count}/{n_src} frames...",
                        )

            # Immediately purge heavy intermediate mask/alpha directories once MP4 is finalized
            shutil.rmtree(work / "matanyone2_alpha", ignore_errors=True)

            out_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)
            used_size = job.get("matanyone_size_used", requested_size)
            size_note = f" MatAnyone 2 dùng {used_size}p." if used_size != requested_size else ""
            cpu_frames = sorted({f for f, _ in _relight_mod.CUDA_FALLBACK_LOG[fallback_mark:] if f is not None})
            job["cpu_fallback_frames"] = cpu_frames
            if cpu_frames:
                size_note += f" CẢNH BÁO: {len(cpu_frames)} frame phải ghép bằng CPU (màu có thể lệch): {cpu_frames[:12]}."
            job.update(
                status="done",
                progress=1.0,
                message=f"Hoàn tất {n_src} frames ({out_mb} MB).{size_note} Phiên vẫn được giữ cho tới khi bấm Xóa phiên.",
                output_path=str(out_mp4),
                output_mb=out_mb,
                disk_mb=_dir_size_mb(work),
            )
            STORE.save_meta(sess)
        except Exception as exc:
            traceback.print_exc()
            job.update(status="error", message=f"Lỗi render: {exc}")
            STORE.save_meta(sess)


# ---------------------------------------------------------------------------
# FastAPI Router (mounted at both "" and "/matting")
# ---------------------------------------------------------------------------
router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def serve_index():
    idx_file = WEB_DIR / "index.html"
    if not idx_file.is_file():
        raise HTTPException(status_code=500, detail="Missing web/index.html")
    html = idx_file.read_text(encoding="utf-8")
    ver_candidates = [int(idx_file.stat().st_mtime_ns)]
    for asset_name in ("app.js", "styles.css"):
        asset_p = WEB_DIR / asset_name
        if asset_p.is_file():
            ver_candidates.append(int(asset_p.stat().st_mtime_ns))
    ver = str(max(ver_candidates))
    html = html.replace('./static/styles.css"', f'./static/styles.css?v={ver}"')
    html = html.replace('./static/app.js"', f'./static/app.js?v={ver}"')
    return HTMLResponse(
        content=html,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@router.get("/static/{filepath:path}")
def serve_static(filepath: str):
    target = (WEB_DIR / filepath).resolve()
    web_root = WEB_DIR.resolve()
    if not str(target).startswith(str(web_root)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    ctype, _ = mimetypes.guess_type(str(target))
    return FileResponse(str(target), media_type=ctype or "application/octet-stream", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@router.get("/api/health")
def health():
    stats = STORE.stats()
    return {
        "ok": True,
        "service": "matting-studio",
        "cuda_available": bool(torch.cuda.is_available()),
        **stats,
    }


@router.post("/api/session")
def create_session():
    _ensure_reaper()
    sess = STORE.create()
    return {"session_id": sess.session_id, "ttl_seconds": STORE.ttl_seconds}


@router.post("/api/session/{sid}/upload/init")
def upload_init(sid: str, req: UploadInitReq):
    sess = STORE.get(sid)
    uid = uuid.uuid4().hex[:12]
    safe_name = Path(req.filename or "upload.bin").name
    ext = Path(safe_name).suffix.lower() or ".bin"
    up_dir = sess.work_dir / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = up_dir / f"{req.role}_{uid}{ext}"
    tmp_path.write_bytes(b"")
    with sess.lock:
        sess.uploads[uid] = {
            "role": req.role,
            "filename": safe_name,
            "path": tmp_path,
            "chunks": {},
            "total_size": int(req.total_size),
        }
    return {"upload_id": uid}


@router.put("/api/session/{sid}/upload/{uid}/chunk")
async def upload_chunk(sid: str, uid: str, request: Request, index: int = Query(0, ge=0)):
    sess = STORE.get(sid)
    with sess.lock:
        up = sess.uploads.get(uid)
        if up is None:
            raise HTTPException(status_code=404, detail="Upload session not found.")
        chunk_dir = up["path"].parent / f"{uid}_chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)

    body = await request.body()
    if len(body) > MAX_CHUNK_BYTES:
        raise HTTPException(status_code=413, detail="Chunk quá 16 MB.")
    chunk_file = chunk_dir / f"{int(index):06d}.part"
    chunk_file.write_bytes(body)
    with sess.lock:
        up["chunks"][int(index)] = chunk_file
    return {"ok": True, "index": int(index), "bytes": len(body)}


def _ingest_uploaded_media(dst_path: Path, frames_dir: Path, is_image: bool, filename: str) -> Tuple[List[Path], int, int, float, float]:
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    try:
        if is_image:
            bgr = _load_bgr(dst_path)
            fp = frames_dir / "00000.jpg"
            cv2.imwrite(str(fp), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            h, w = bgr.shape[:2]
            return [fp], w, h, 30.0, 0.0

        meta = get_video_metadata(dst_path)
        frames = extract_frames(dst_path, frames_dir)
        fps = float(meta.fps or 30.0)
        w, h = int(meta.width), int(meta.height)
        if w <= 0 or h <= 0:
            sample_bgr = cv2.imread(str(frames[0]))
            if sample_bgr is None:
                raise RuntimeError("Không thể giải mã khung hình đầu tiên.")
            h, w = sample_bgr.shape[:2]
        dur = float(len(frames)) / max(fps, 1.0)
        return [Path(p) for p in frames], w, h, fps, dur
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        dst_path.unlink(missing_ok=True)
        shutil.rmtree(frames_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Không thể đọc file media '{filename}': {exc}") from exc


@router.post("/api/session/{sid}/upload/{uid}/complete")
def upload_complete(sid: str, uid: str):
    sess = STORE.get(sid)
    with sess.lock:
        up = sess.uploads.pop(uid, None)
    if up is None:
        raise HTTPException(status_code=404, detail="Upload not found.")

    dst_path: Path = up["path"]
    chunk_dir = dst_path.parent / f"{uid}_chunks"
    if up["chunks"]:
        with open(dst_path, "wb") as out_f:
            for idx in sorted(up["chunks"].keys()):
                part = up["chunks"][idx]
                out_f.write(part.read_bytes())
        shutil.rmtree(chunk_dir, ignore_errors=True)

    if not dst_path.exists() or dst_path.stat().st_size <= 0:
        dst_path.unlink(missing_ok=True)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="File tải lên bị rỗng (0 byte). Hãy chọn lại file.")

    ext = dst_path.suffix.lower()
    role = up["role"]
    is_image = ext in IMAGE_SUFFIXES
    with sess.lock:
        if any(j.get("status") == "running" for j in (*sess.jobs.values(), *sess.track_jobs.values())):
            raise HTTPException(status_code=409, detail="Đang render hoặc theo dõi; không thể thay media.")
    frames_dir = sess.work_dir / ("src_frames" if role == "source" else "bg_frames")
    frames, w, h, fps, dur = _ingest_uploaded_media(dst_path, frames_dir, is_image, up["filename"])

    if role == "source":
        with sess.lock:
            if sess.src_media and Path(sess.src_media).exists():
                Path(sess.src_media).unlink(missing_ok=True)
            sess.src_media = str(dst_path)
            sess.src_filename = up["filename"]
            sess.src_is_image = is_image
            sess.src_frames = frames
            sess.fps = fps
            sess.width = w
            sess.height = h
            sess.confirmed_masks.clear()
            sess.undo_stacks.clear()
            sess.birefnet_alpha_by_frame.clear()
            sess.tracked_masks = []
            sess.keyframe_source.clear()
            sess.track_flags.clear()
            sess.track_stale_frames.clear()
            shutil.rmtree(sess.work_dir / "tracked_masks", ignore_errors=True)
            shutil.rmtree(sess.work_dir / "confirmed_masks", ignore_errors=True)
            sess.matte_cache.clear()
            sess.comp_cache.clear()
            sess.preview_auto_cache.clear()
            sess.optical_profile_cache = None
    else:
        with sess.lock:
            if sess.bg_media and Path(sess.bg_media).exists():
                Path(sess.bg_media).unlink(missing_ok=True)
            sess.bg_media = str(dst_path)
            sess.bg_filename = up["filename"]
            sess.bg_is_image = is_image
            sess.bg_frames = frames
            sess.bg_fps = fps
            sess.bg_width = w
            sess.bg_height = h
            sess.bg_cache.clear()
            sess.comp_cache.clear()

    STORE.save_meta(sess)

    return {
        "role": role,
        "filename": up["filename"],
        "frame_count": len(frames),
        "fps": round(fps, 2),
        "width": w,
        "height": h,
        "duration": round(dur, 2),
        "is_image": is_image,
        "disk_mb": _dir_size_mb(sess.work_dir),
    }


@router.get("/api/session/{sid}/frame/{idx}")
def get_frame(
    sid: str,
    idx: int,
    view: str = Query("raw"),
    max_dim: int = Query(1440, ge=64, le=4096),
):
    sess = STORE.get(sid)
    with sess.lock:
        if not sess.src_frames:
            raise HTTPException(status_code=404, detail="Chưa có video/ảnh gốc.")
        f_idx = int(np.clip(idx, 0, len(sess.src_frames) - 1))
        src_bgr = _load_bgr(sess.src_frames[f_idx])
        mask = _load_session_frame_mask(sess, f_idx)
        alpha = sess.birefnet_alpha_by_frame.get(f_idx)

    src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
    out_rgb = src_rgb
    if view == "overlay" and mask is not None and np.any(mask > 0):
        out_rgb = legacy_app._render_photoshop_green_selection(src_rgb, mask, alpha)
    elif view == "cutout" and (alpha is not None or mask is not None):
        a_use = alpha if alpha is not None else mask.astype(np.float32)
        out_rgb = legacy_app._make_checkerboard_cutout(src_bgr, a_use)
    elif view == "alpha" and (alpha is not None or mask is not None):
        a_use = alpha if alpha is not None else mask.astype(np.float32)
        u8 = np.clip(a_use * 255.0, 0, 255).astype(np.uint8)
        out_rgb = np.stack([u8, u8, u8], axis=-1)

    h, w = out_rgb.shape[:2]
    if max(h, w) > max_dim:
        scale = float(max_dim) / float(max(h, w))
        out_rgb = cv2.resize(out_rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Encode error")
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/api/session/{sid}/auto-cut")
def auto_cut(sid: str, req: AutoCutReq):
    sess = STORE.get(sid)
    with sess.lock:
        if any(j.get("status") == "running" for j in sess.jobs.values()):
            raise HTTPException(status_code=409, detail="Đang render; không thể sửa keyframe.")
        if not sess.src_frames:
            raise HTTPException(status_code=400, detail="Chưa tải video/ảnh gốc.")
        f_idx = int(np.clip(req.frame_idx, 0, len(sess.src_frames) - 1))
        src_bgr = _load_bgr(sess.src_frames[f_idx])

        use_ai = legacy_app._is_ai_engine(_resolve_engine_label(req.engine))
        alpha = None
        if req.mode == "chroma":
            if use_ai:
                alpha_raw = run_birefnet_matting(src_bgr, max_size=1024)
                alpha, _, _ = heal_universal_structural_defects(src_bgr, alpha_raw, clean_green_crevices=True)
                mask = (alpha >= 0.45).astype(np.uint8)
            else:
                mask = auto_chroma_key_mask(src_bgr)
        elif req.mode == "semantic":
            mask, alpha = auto_cut_semantic(src_bgr, max_size=1024)
        elif req.mode in ("hands_product", "universal_hybrid"):
            mask, alpha = auto_cut_universal_hybrid(
                src_bgr,
                max_size=1024,
                prefer_best_checkpoint=use_ai,
            )
        else:
            alpha = run_birefnet_matting(src_bgr, max_size=1024)
            mask = (alpha >= 0.45).astype(np.uint8)

        release_neural_models()
        try:
            new_mask, _ = heal_keyframe_gaps(src_bgr, mask)
        finally:
            release_sam2_cache()
        _save_confirmed_mask(sess, f_idx, new_mask, push_undo=True)
        if alpha is None:
            sess.birefnet_alpha_by_frame.pop(f_idx, None)
        else:
            sess.birefnet_alpha_by_frame[f_idx] = np.where((mask > 0) & (new_mask == 0), 0, alpha)
        fg_pct = round(float(np.mean(new_mask > 0)) * 100.0, 1)
        confirmed_list = sorted(sess.confirmed_masks.keys())
        disk_mb = _dir_size_mb(sess.work_dir)

    return {"ok": True, "frame_idx": f_idx, "fg_pct": fg_pct, "confirmed_frames": confirmed_list, "keyframes": _keyframes(sess), "disk_mb": disk_mb}


@router.post("/api/session/{sid}/strokes")
def apply_strokes(sid: str, req: StrokesReq):
    sess = STORE.get(sid)
    with sess.lock:
        if any(j.get("status") == "running" for j in sess.jobs.values()):
            raise HTTPException(status_code=409, detail="Đang render; không thể sửa keyframe.")
        if not sess.src_frames:
            raise HTTPException(status_code=400, detail="Chưa tải video/ảnh gốc.")
        f_idx = int(np.clip(req.frame_idx, 0, len(sess.src_frames) - 1))
        src_bgr = _load_bgr(sess.src_frames[f_idx])
        h, w = src_bgr.shape[:2]
        prev_mask = _load_session_frame_mask(sess, f_idx)
        prev_alpha = sess.birefnet_alpha_by_frame.get(f_idx)
        fg_strokes = _decode_b64_mask(req.fg_mask_b64, h, w)
        bg_strokes = _decode_b64_mask(req.bg_mask_b64, h, w)
        box_xyxy: Optional[Tuple[int, int, int, int]] = None
        if req.box_xyxy is not None:
            if len(req.box_xyxy) != 4:
                raise HTTPException(status_code=400, detail="Khung khoanh vùng cần đúng 4 tọa độ [x0, y0, x1, y1].")
            bx0, by0, bx1, by1 = (int(v) for v in req.box_xyxy)
            if bx1 - bx0 < 8 or by1 - by0 < 8:
                raise HTTPException(status_code=400, detail="Khung khoanh vùng quá nhỏ, hãy kéo rộng hơn quanh chủ thể.")
            box_xyxy = (bx0, by0, bx1, by1)

        has_fg = bool(np.any(fg_strokes > 0))
        has_bg = bool(np.any(bg_strokes > 0))
        if not has_fg and not has_bg and box_xyxy is None:
            raise HTTPException(status_code=400, detail="Hãy kéo khung chọn hoặc tô nét Xanh/Đỏ trên ảnh trước khi áp dụng.")
        if not has_fg and box_xyxy is None and (prev_mask is None or not np.any(prev_mask > 0)):
            raise HTTPException(status_code=400, detail="Chưa có vùng chọn để xóa. Hãy khoanh vùng, bấm 'AI Toàn diện' hoặc tô nét Xanh trước.")

        rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
        use_ai = legacy_app._is_ai_engine(_resolve_engine_label(req.engine))
        new_mask, new_alpha = smart_roto_brush_refine(
            rgb,
            prev_mask,
            prev_alpha,
            fg_strokes,
            bg_strokes,
            box_xyxy=box_xyxy,
            smart_mode=bool(req.smart_red_subtract and use_ai),
            prefer_best_checkpoint=use_ai,
        )

        _save_confirmed_mask(sess, f_idx, new_mask, push_undo=True)
        sess.birefnet_alpha_by_frame[f_idx] = new_alpha
        fg_pct = round(float(np.mean(new_mask > 0)) * 100.0, 1)
        confirmed_list = sorted(sess.confirmed_masks.keys())
        disk_mb = _dir_size_mb(sess.work_dir)

    return {"ok": True, "frame_idx": f_idx, "fg_pct": fg_pct, "confirmed_frames": confirmed_list, "keyframes": _keyframes(sess), "disk_mb": disk_mb}


@router.post("/api/session/{sid}/undo")
def undo_mask(sid: str, req: FrameActionReq):
    sess = STORE.get(sid)
    with sess.lock:
        if any(j.get("status") == "running" for j in sess.jobs.values()):
            raise HTTPException(status_code=409, detail="Đang render; không thể sửa keyframe.")
        f_idx = int(max(0, req.frame_idx))
        stack = sess.undo_stacks.get(f_idx) or []
        if not stack:
            return {"ok": False, "message": "Không còn bước hoàn tác.", "confirmed_frames": sorted(sess.confirmed_masks.keys()), "keyframes": _keyframes(sess)}
        item = stack.pop()
        if isinstance(item, tuple):
            prev_mask, prev_alpha = item
        else:
            prev_mask, prev_alpha = item, None
        if prev_alpha is not None:
            sess.birefnet_alpha_by_frame[f_idx] = prev_alpha
        else:
            sess.birefnet_alpha_by_frame.pop(f_idx, None)
        _save_confirmed_mask(sess, f_idx, prev_mask, push_undo=False, source=sess.keyframe_source.get(f_idx, "manual"), heal_pinholes=False)
        return {"ok": True, "confirmed_frames": sorted(sess.confirmed_masks.keys()), "keyframes": _keyframes(sess), "disk_mb": _dir_size_mb(sess.work_dir)}


@router.post("/api/session/{sid}/reset-mask")
def reset_mask(sid: str, req: FrameActionReq):
    sess = STORE.get(sid)
    with sess.lock:
        if any(j.get("status") == "running" for j in sess.jobs.values()):
            raise HTTPException(status_code=409, detail="Đang render; không thể sửa keyframe.")
        f_idx = int(max(0, req.frame_idx))
        _mark_track_stale(sess, f_idx)
        sess.keyframe_source.pop(f_idx, None)
        old_p = sess.confirmed_masks.pop(f_idx, None)
        if old_p is not None and old_p.is_file():
            old_p.unlink(missing_ok=True)
        sess.birefnet_alpha_by_frame.pop(f_idx, None)
        sess.matte_cache.clear()
        sess.comp_cache.clear()
        sess.preview_auto_cache.clear()
        sess.optical_profile_cache = None
        STORE.save_meta(sess)
        return {"ok": True, "confirmed_frames": sorted(sess.confirmed_masks.keys()), "keyframes": _keyframes(sess), "disk_mb": _dir_size_mb(sess.work_dir)}


@router.post("/api/session/{sid}/analyze-prompts")
def analyze_prompts(sid: str, req: AnalyzePromptsReq):
    sess = STORE.get(sid)
    with sess.lock:
        if not sess.src_frames:
            raise HTTPException(status_code=400, detail="Chưa tải video/ảnh gốc lên để phân tích.")
        frames = list(sess.src_frames)
        masks = [_load_session_frame_mask(sess, i) for i in range(len(frames))]
        mask_sig = tuple(
            (k, p.stat().st_mtime_ns) for k, p in sorted(sess.confirmed_masks.items()) if p.is_file()
        )
        prof_key: Tuple[object, ...] = (len(frames), str(frames[0]), mask_sig, bool(req.use_vision_ai))
        cached_prof = sess.optical_profile_cache

    reused_profile = False
    if not req.force_reanalyze and cached_prof is not None and cached_prof[0] == prof_key:
        profile = cached_prof[1]
        reused_profile = True
    else:
        profile = analyze_video_optical_profile(frames, fg_masks=masks, sample_count=4, use_vision_ai=bool(req.use_vision_ai))
        with sess.lock:
            sess.optical_profile_cache = (prof_key, profile)

    prompts = generate_matched_background_prompts(
        profile,
        target_background_vi=req.target_background_vi,
        subject_description_vi=req.subject_description_vi,
        use_local_llm=bool(req.use_local_llm),
        variation_seed=int(max(0, req.variation_seed)),
    )
    sampled_urls = [
        f"api/session/{sid}/frame/{i}?view=raw&max_dim=480"
        for i in profile.get("sampled_indices", [0])
    ]
    return {
        "ok": True,
        "sampled_indices": profile.get("sampled_indices", [0]),
        "sampled_urls": sampled_urls,
        "variation_seed": int(prompts.get("variation_seed", req.variation_seed)),
        "reused_profile": reused_profile,
        "telemetry_cards": prompts["telemetry_cards"],
        "clean_plate_prompt": prompts["clean_plate_prompt"],
        "v2v_prompt": prompts["v2v_prompt"],
        "still_bg_prompt": prompts["still_bg_prompt"],
        "full_markdown": prompts["full_markdown"],
    }


@router.post("/api/session/{sid}/preview")
def preview_composite(sid: str, req: PreviewReq):
    t0 = time.perf_counter()
    sess = STORE.get(sid)
    with sess.lock, MATTE_MODEL_LOCK:
        src_rgb, comp_rgb, fg_rgb, alpha, scr_mask, auto_tracked = _interactive_gpu_call(
            lambda: _compute_preview_bundle(sess, req)
        )

    diag_label = DIAG_MAP.get(req.diag_mode, legacy_app.PREVIEW_DIAG_SPLIT)
    left_rgb, right_rgb = legacy_app._render_preview_view(
        src_rgb,
        comp_rgb,
        fg_rgb,
        alpha,
        scr_mask,
        diag_mode=diag_label,
        zoom=1.0,
        pan_x=0.5,
        pan_y=0.5,
    )
    h, w = left_rgb.shape[:2]
    max_dim = max(256, min(2160, int(req.max_preview_dim or 1080)))
    if max(h, w) > max_dim:
        scale = float(max_dim) / float(max(h, w))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        left_rgb = cv2.resize(left_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        right_rgb = cv2.resize(right_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = nh, nw

    return {
        "left_b64": _encode_jpeg_b64(left_rgb, quality=88),
        "right_b64": _encode_jpeg_b64(right_rgb, quality=88),
        "width": w,
        "height": h,
        "auto_tracked": bool(auto_tracked),
        "tracked": bool(req.frame_idx not in sess.track_stale_frames and 0 <= req.frame_idx < len(sess.tracked_masks) and sess.tracked_masks[req.frame_idx].is_file()),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


@router.get("/api/session/{sid}/state")
def get_session_state(sid: str):
    """Return full work-in-progress session state so browser F5/reopen resumes seamlessly."""
    sess = STORE.get(sid)
    with sess.lock:
        src_meta = None
        if sess.src_frames:
            src_meta = {
                "filename": sess.src_filename or (Path(sess.src_media).name if sess.src_media else "source"),
                "frame_count": len(sess.src_frames),
                "fps": round(float(sess.fps or 30.0), 2),
                "width": int(sess.width),
                "height": int(sess.height),
                "is_image": bool(sess.src_is_image),
            }
        bg_meta = None
        if sess.bg_frames:
            bg_meta = {
                "filename": sess.bg_filename or (Path(sess.bg_media).name if sess.bg_media else "background"),
                "frame_count": len(sess.bg_frames),
                "fps": round(float(sess.bg_fps or 30.0), 2),
                "width": int(sess.bg_width),
                "height": int(sess.bg_height),
                "is_image": bool(sess.bg_is_image),
            }
        confirmed_list = sorted(sess.confirmed_masks.keys())
        active_job = None
        if sess.jobs:
            running = [j for j in sess.jobs.values() if j.get("status") == "running"]
            latest = running[-1] if running else list(sess.jobs.values())[-1]
            jid = str(latest.get("job_id", ""))
            dl_url = f"api/session/{sid}/download?kind=video&job_id={jid}&cleanup=0" if latest.get("status") == "done" else ""
            active_job = {
                "job_id": jid,
                "status": latest.get("status", ""),
                "progress": round(float(latest.get("progress", 0.0)), 3),
                "message": latest.get("message", ""),
                "output_mb": latest.get("output_mb", 0.0),
                "disk_mb": latest.get("disk_mb", 0.0),
                "download_url": dl_url,
                "qa_report": latest.get("qa_report"),
            }
        disk_mb = _dir_size_mb(sess.work_dir)
    return {
        "session_id": sid,
        "disk_mb": disk_mb,
        "src_meta": src_meta,
        "bg_meta": bg_meta,
        "confirmed_frames": confirmed_list,
        "keyframes": _keyframes(sess),
        "track_flags": [{"frame": k, "reason": v} for k, v in sorted(sess.track_flags.items())],
        "tracked_count": sum(p.is_file() and i not in sess.track_stale_frames for i, p in enumerate(sess.tracked_masks)),
        "track_stale": bool(sess.track_stale_frames),
        "track_job": ({k: v for k, v in list(sess.track_jobs.values())[-1].items() if k in ("job_id", "status", "progress", "message")} if sess.track_jobs else None),
        "active_job": active_job,
    }


class TrackReq(BaseModel):
    start: Optional[int] = None
    end: Optional[int] = None
    auto_detect_new: bool = True
    sample_step: int = Field(default=6, ge=1)
    heal_keyframe_gaps: bool = False


def _run_track_job(sess: SessionState, jid: str, req: TrackReq) -> None:
    with _heavy_job():
        job = sess.track_jobs[jid]
        stage_dir = sess.work_dir / ("track_stage_" + jid)
        try:
            with sess.lock:
                if req.heal_keyframe_gaps:
                    job.update(message="Đang chữa khe nền keyframe...")
                    frames = sorted(k for k, p in sess.confirmed_masks.items() if p.is_file())
                    _heal_confirmed_keyframes(sess, frames)
                _heal_keyframe_pinholes(sess)
                keyframes = {k: load_mask(p) for k, p in sess.confirmed_masks.items() if p.is_file()}
                existing = {i: p for i, p in enumerate(sess.tracked_masks) if p.is_file()}
                revision = sess.track_revision
            result = track_with_keyframes(sess.work_dir / "src_frames", stage_dir, keyframes,
                start=req.start, end=req.end, existing=existing, auto_detect_new=req.auto_detect_new,
                sample_step=req.sample_step, progress_cb=lambda progress, message: job.update(progress=progress, message=message),
                cancel_cb=job["cancel_event"].is_set,
                frame_cb=lambda idx, path: job.update(last_frame=int(idx), last_path=str(path)))
            with sess.lock:
                if job["cancel_event"].is_set():
                    raise TrackingCancelled()
                if revision != sess.track_revision:
                    raise RuntimeError("Keyframe đã thay đổi trong khi track; hãy chạy lại.")
                dest_dir = sess.work_dir / "tracked_masks"
                dest_dir.mkdir(parents=True, exist_ok=True)
                for idx, path in list(result.mask_paths.items()):
                    if Path(path).parent == stage_dir and Path(path).is_file():
                        dest = dest_dir / f"{idx:05d}.png"
                        os.replace(path, dest)
                        result.mask_paths[idx] = dest
                for idx, mask in result.auto_keyframes.items():
                    _save_confirmed_mask(sess, idx, mask, push_undo=False, source="auto")
                n = len(sess.src_frames)
                sess.tracked_masks = [result.mask_paths.get(i, sess.work_dir / "tracked_masks" / f"{i:05d}.png") for i in range(n)]
                lo = max(0, req.start if req.start is not None else 0)
                hi = min(n - 1, req.end if req.end is not None else n - 1)
                sess.track_stale_frames.difference_update(range(lo, hi + 1))
                sess.track_flags = {k: v for k, v in sess.track_flags.items() if not lo <= k <= hi}
                sess.track_flags.update(result.flags)
                job.update(message="Đang tự kiểm lỗ thủng trong mask...")
                pinholes = _heal_tracked_pinholes(sess.src_frames, sess.tracked_masks, list(range(lo, hi + 1)))
                sess.matte_cache.clear()
                sess.comp_cache.clear()
                sess.preview_auto_cache.clear()
                done_msg = "Đã hoàn tất theo dõi." + (
                    f" Tự vá lỗ thủng ở {len(pinholes)} frame ({sum(pinholes.values())} px)." if pinholes else " Không frame nào bị thủng.")
                job.update(status="done", progress=1.0, message=done_msg, pinhole_frames=sorted(pinholes),
                           flags=[{"frame": k, "reason": v} for k, v in sorted(result.flags.items())],
                           auto_keyframes=sorted(result.auto_keyframes))
        except TrackingCancelled:
            with sess.lock:
                job.update(status="cancelled", message="Đã hủy theo dõi.")
                sess.track_stale_frames.update(range(max(0, req.start or 0), min(len(sess.src_frames) - 1, req.end if req.end is not None else len(sess.src_frames) - 1) + 1))
        except Exception as exc:
            traceback.print_exc()
            with sess.lock:
                job.update(status="error", message=f"Lỗi theo dõi: {exc}")
                sess.track_stale_frames.update(range(max(0, req.start or 0), min(len(sess.src_frames) - 1, req.end if req.end is not None else len(sess.src_frames) - 1) + 1))
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
            STORE.save_meta(sess)


@router.post("/api/session/{sid}/track")
def start_track(sid: str, req: TrackReq):
    sess = STORE.get(sid)
    with sess.lock:
        if not sess.confirmed_masks:
            raise HTTPException(status_code=400, detail="Chưa có keyframe; hãy chọn vùng trước khi theo dõi.")
        if any(j.get("status") == "running" for j in (*sess.jobs.values(), *sess.track_jobs.values())):
            raise HTTPException(status_code=409, detail="Đang render hoặc theo dõi.")
        n = len(sess.src_frames)
        if not n or (req.start is not None and not 0 <= req.start < n) or (req.end is not None and not 0 <= req.end < n) or (req.start is not None and req.end is not None and req.start > req.end):
            raise HTTPException(status_code=400, detail="Khoảng frame không hợp lệ.")
        jid = uuid.uuid4().hex[:10]
        sess.track_jobs[jid] = {"job_id": jid, "status": "running", "progress": 0.0, "message": "Đang chuẩn bị theo dõi...", "flags": [], "auto_keyframes": [], "cancel_event": threading.Event()}
        STORE.save_meta(sess)
    threading.Thread(target=_run_track_job, args=(sess, jid, req), daemon=True).start()
    return {"ok": True, "job_id": jid}


@router.get("/api/session/{sid}/track/{job_id}")
def track_status(sid: str, job_id: str):
    sess = STORE.get(sid)
    with sess.lock:
        job = sess.track_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ theo dõi.")
        return {k: job.get(k, [] if k in ("flags", "auto_keyframes") else "") for k in ("status", "progress", "message", "flags", "auto_keyframes")} | {"keyframes": _keyframes(sess), "last_frame": job.get("last_frame")}


@router.get("/api/session/{sid}/track/{job_id}/live")
def track_live_frame(sid: str, job_id: str, max_dim: int = Query(720, ge=64, le=2048)):
    """Overlay of the frame the running track job wrote most recently (watch tracking as it happens)."""
    sess = STORE.get(sid)
    with sess.lock:
        job = sess.track_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ theo dõi.")
        idx, mask_path = job.get("last_frame"), job.get("last_path")
        if idx is None or not 0 <= int(idx) < len(sess.src_frames):
            raise HTTPException(status_code=404, detail="Chưa có frame nào được track.")
        src_path = sess.src_frames[int(idx)]
    src_bgr = _load_bgr(src_path)
    mask = load_mask(Path(mask_path)) if mask_path and Path(mask_path).is_file() else None
    if mask is None:  # stage file already moved into tracked_masks when the job finished
        done_path = sess.work_dir / "tracked_masks" / f"{int(idx):05d}.png"
        mask = load_mask(done_path) if done_path.is_file() else None
    src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
    out_rgb = legacy_app._render_photoshop_green_selection(src_rgb, mask, None) if mask is not None and np.any(mask > 0) else src_rgb
    h, w = out_rgb.shape[:2]
    if max(h, w) > max_dim:
        s = float(max_dim) / float(max(h, w))
        out_rgb = cv2.resize(out_rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Encode error")
    return Response(content=buf.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Frame-Index": str(int(idx))})


@router.post("/api/session/{sid}/track/{job_id}/cancel")
def cancel_track(sid: str, job_id: str):
    sess = STORE.get(sid)
    with sess.lock:
        job = sess.track_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ theo dõi.")
        if job.get("status") == "running" and job.get("cancel_event"):
            job["cancel_event"].set()
    return {"ok": True}


@router.post("/api/session/{sid}/keyframe/lock")
def lock_keyframe(sid: str, req: FrameActionReq):
    sess = STORE.get(sid)
    with sess.lock:
        if any(j.get("status") == "running" for j in sess.jobs.values()):
            raise HTTPException(status_code=409, detail="Đang render; không thể sửa keyframe.")
        if not 0 <= req.frame_idx < len(sess.src_frames):
            raise HTTPException(status_code=400, detail="Frame không hợp lệ.")
        mask = _load_session_frame_mask(sess, req.frame_idx)
        if mask is None:
            candidates = [v[0] for k, v in sess.preview_auto_cache.items() if k[0] == req.frame_idx]
            mask = candidates[-1] if candidates else None
        if mask is None:
            raise HTTPException(status_code=400, detail="Frame chưa có mask hiển thị.")
        _save_confirmed_mask(sess, req.frame_idx, mask, source="manual")
        return {"ok": True, "confirmed_frames": sorted(sess.confirmed_masks), "keyframes": _keyframes(sess)}


@router.post("/api/session/{sid}/keyframe/heal-gaps")
def heal_gaps(sid: str, req: HealKeyframeGapsReq):
    sess = STORE.get(sid)
    with sess.lock:
        if any(j.get("status") == "running" for j in (*sess.jobs.values(), *sess.track_jobs.values())):
            raise HTTPException(status_code=409, detail="Đang render hoặc theo dõi; không thể chữa keyframe.")
        frames = sorted(sess.confirmed_masks if req.frames is None else set(req.frames))
        for f_idx in frames:
            path = sess.confirmed_masks.get(f_idx)
            if not 0 <= f_idx < len(sess.src_frames) or path is None or not path.is_file():
                raise HTTPException(status_code=400, detail=f"Khung {f_idx} chưa có keyframe hợp lệ.")
        healed = _heal_confirmed_keyframes(sess, frames)
        return {"ok": True, "healed": healed, "keyframes": _keyframes(sess), "confirmed_frames": sorted(sess.confirmed_masks)}


@router.post("/api/session/{sid}/render")
def start_render(sid: str, req: RenderReq):
    sess = STORE.get(sid)
    with sess.lock:
        if not sess.src_frames:
            raise HTTPException(status_code=400, detail="Chưa có video/ảnh gốc để xuất.")
        if any(j.get("status") == "running" for j in sess.track_jobs.values()):
            raise HTTPException(status_code=409, detail="Đang theo dõi mask.")
        for active in sess.jobs.values():
            if active.get("status") == "running":
                return {"job_id": active["job_id"], "status": "running"}
        jid = uuid.uuid4().hex[:10]
        sess.jobs[jid] = {
            "job_id": jid,
            "status": "running",
            "progress": 0.01,
            "message": "Đang chuẩn bị render...",
            "output_path": "",
            "output_mb": 0.0,
            "disk_mb": _dir_size_mb(sess.work_dir),
        }
    STORE.save_meta(sess)

    t = threading.Thread(target=_run_render_job, args=(sess, jid, req), daemon=True)
    t.start()
    return {"job_id": jid, "status": "running"}


@router.get("/api/session/{sid}/render/{jid}")
def render_status(sid: str, jid: str):
    sess = STORE.get(sid)
    with sess.lock:
        job = sess.jobs.get(jid)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ render.")
    dl_url = f"api/session/{sid}/download?kind=video&job_id={jid}&cleanup=0" if job.get("status") == "done" else ""
    return {
        "job_id": jid,
        "status": job["status"],
        "progress": round(float(job.get("progress", 0.0)), 3),
        "message": job.get("message", ""),
        "output_mb": job.get("output_mb", 0.0),
        "disk_mb": job.get("disk_mb", 0.0),
        "download_url": dl_url,
        "qa_report": job.get("qa_report"),
    }


@router.get("/api/session/{sid}/download")
def download_result(
    sid: str,
    kind: str = Query("video"),
    job_id: str = Query(""),
    frame_idx: int = Query(0),
    cleanup: int = Query(1),
    engine: str = Query("matanyone2"),
    use_pymatting_fg: int = Query(1),
):
    sess = STORE.get(sid)
    if kind == "cutout":
        with sess.lock:
            if not sess.src_frames:
                raise HTTPException(status_code=400, detail="Chưa có khung hình gốc.")
            f_idx = int(np.clip(frame_idx, 0, len(sess.src_frames) - 1))
            src_bgr = _load_bgr(sess.src_frames[f_idx])
            req = PreviewReq(frame_idx=f_idx, matting_engine=engine, use_pymatting_fg=bool(use_pymatting_fg))
            fg_clean, alpha, _, _ = _get_matte_and_fg(sess, f_idx, src_bgr, req)
            a_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
            rgba = np.dstack([fg_clean, a_u8])
            file_path = sess.work_dir / f"cutout_frame_{f_idx:05d}.png"
            cv2.imwrite(str(file_path), rgba)
        media_type = "image/png"
        dl_name = f"tach_nen_f{f_idx:05d}.png"
    else:
        with sess.lock:
            job = sess.jobs.get(job_id) if job_id else None
            if job is None:
                done_jobs = [j for j in sess.jobs.values() if j.get("status") == "done"]
                job = done_jobs[-1] if done_jobs else None
        if job is None or not job.get("output_path") or not Path(job["output_path"]).is_file():
            raise HTTPException(status_code=404, detail="Chưa có video thành phẩm để tải.")
        file_path = Path(job["output_path"])
        media_type = "video/mp4"
        dl_name = "AGY_TachNen_GhepCanh.mp4"

    file_size = file_path.stat().st_size

    def _stream_and_purge():
        sent = 0
        try:
            with open(file_path, "rb") as f:
                while True:
                    chunk = f.read(256 * 1024)
                    if not chunk:
                        break
                    sent += len(chunk)
                    yield chunk
        finally:
            if int(cleanup) == 1 and sent == file_size:
                STORE.cleanup(sid, release_gpu=True)

    return StreamingResponse(
        _stream_and_purge(),
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{dl_name}"',
            "Content-Length": str(file_size),
            "Cache-Control": "no-store",
        },
    )


@router.post("/api/release-memory")
def release_memory_soon(now: int = 0):
    """Browser tab closed (sendBeacon): free models after a short grace period unless work resumes."""
    if int(now) == 1:
        return {"released": release_idle_memory()}
    with _ACTIVITY_LOCK:
        _ACTIVITY["tab_closed_at"] = time.time()
    return {"scheduled_in_s": IDLE_RELEASE_AFTER_TAB_CLOSE_SECONDS}


@router.post("/api/session/{sid}/cleanup")
@router.delete("/api/session/{sid}")
def cleanup_session(sid: str):
    freed = STORE.cleanup(sid, release_gpu=True)
    return {"cleaned": True, "freed_mb": freed}


def _redirect_matting_slash(request: Request):
    loc = "/matting/" + (f"?{request.url.query}" if request.url.query else "")
    return RedirectResponse(url=loc, status_code=302)


def create_app() -> FastAPI:
    app = FastAPI(title="AGY SOTA Roto-Brush & Matting Studio")
    app.include_router(router, prefix="")
    app.include_router(router, prefix="/matting")
    app.add_api_route("/matting", _redirect_matting_slash, methods=["GET"], include_in_schema=False)

    @app.middleware("http")
    async def _track_api_activity(request: Request, call_next):
        path = request.url.path
        if "/api/" in path and not path.endswith("/release-memory"):
            _note_api_activity()
        return await call_next(request)

    _ensure_idle_watch()
    return app


app = create_app()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AGY Roto-Brush & SOTA Matting FastAPI Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7883)
    args, _ = parser.parse_known_args()
    _set_process_priority("below_normal")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
