import numpy as np
from fastapi.testclient import TestClient

import studio_server


def test_idle_release_frees_caches_but_waits_for_running_jobs(tmp_path, monkeypatch) -> None:
    store = studio_server.SessionStore(base_dir=tmp_path / "sessions", ttl_seconds=600)
    monkeypatch.setattr(studio_server, "STORE", store)
    released = []
    monkeypatch.setattr(studio_server, "release_neural_models", lambda *a, **k: released.append("neural"))
    monkeypatch.setattr(studio_server, "release_sam2_cache", lambda: released.append("sam2"))
    client = TestClient(studio_server.app)

    sid = client.post("/matting/api/session").json()["session_id"]
    sess = store.get(sid)
    sess.comp_cache["k"] = np.zeros((4, 4, 3), np.uint8)
    sess.matte_cache["k"] = np.zeros((4, 4), np.float32)
    sess.birefnet_alpha_by_frame[0] = np.ones((4, 4), np.float32)

    sess.jobs["j"] = {"status": "running"}
    assert studio_server.release_idle_memory() is False
    assert len(sess.comp_cache) == 1 and not released

    sess.jobs["j"]["status"] = "done"
    assert studio_server.release_idle_memory() is True
    assert len(sess.comp_cache) == 0 and len(sess.matte_cache) == 0
    assert "neural" in released and "sam2" in released
    # User data (per-frame BiRefNet alpha) is not a cache and must survive
    assert 0 in sess.birefnet_alpha_by_frame


def test_tab_close_beacon_schedules_release_and_new_requests_cancel_it(tmp_path, monkeypatch) -> None:
    store = studio_server.SessionStore(base_dir=tmp_path / "sessions", ttl_seconds=600)
    monkeypatch.setattr(studio_server, "STORE", store)
    client = TestClient(studio_server.app)

    r = client.post("/matting/api/release-memory")
    assert r.status_code == 200 and r.json()["scheduled_in_s"] == studio_server.IDLE_RELEASE_AFTER_TAB_CLOSE_SECONDS
    assert studio_server._ACTIVITY["tab_closed_at"] > 0
    client.get("/matting/api/health")
    assert studio_server._ACTIVITY["tab_closed_at"] == 0.0


def test_delete_session_releases_everything_and_stops_its_tracking(tmp_path, monkeypatch) -> None:
    import threading

    store = studio_server.SessionStore(base_dir=tmp_path / "sessions", ttl_seconds=600)
    monkeypatch.setattr(studio_server, "STORE", store)
    calls = []
    monkeypatch.setattr(studio_server, "release_idle_memory", lambda: calls.append("release") or True)
    client = TestClient(studio_server.app)

    sid = client.post("/matting/api/session").json()["session_id"]
    keep = client.post("/matting/api/session").json()["session_id"]
    sess = store.get(sid)
    ev = threading.Event()
    sess.track_jobs["t"] = {"status": "running", "cancel_event": ev}
    work = sess.work_dir

    r = client.post(f"/matting/api/session/{sid}/cleanup")
    assert r.status_code == 200 and r.json()["cleaned"] is True
    assert ev.is_set(), "running tracking of the deleted session must be cancelled"
    assert calls == ["release"], "deleting a session must hand all models/VRAM/RAM back"
    assert not work.exists()
    assert store.get(keep).work_dir.exists(), "other sessions stay untouched"
