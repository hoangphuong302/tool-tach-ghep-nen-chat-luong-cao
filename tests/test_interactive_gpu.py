import torch

import studio_server as S


def test_interactive_call_caps_retries_on_oom_and_restores_priority(monkeypatch):
    calls = []
    monkeypatch.setattr(S, "cap_cuda_memory_to_dedicated", lambda *a, **k: calls.append("cap"))
    monkeypatch.setattr(S, "release_neural_models", lambda *a, **k: calls.append("release_models"))
    monkeypatch.setattr(S, "release_sam2_cache", lambda *a, **k: calls.append("release_sam2"))
    monkeypatch.setattr(S, "clear_vram", lambda *a, **k: calls.append("clear"))
    monkeypatch.setattr(S, "_set_process_priority", lambda lvl: calls.append("prio_" + lvl))
    monkeypatch.setattr(S, "_any_job_running", lambda: False)
    n = {"i": 0}

    def fn():
        n["i"] += 1
        if n["i"] == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "ok"

    assert S._interactive_gpu_call(fn) == "ok"
    assert calls[0] == "prio_normal" and calls[1] == "cap"
    assert {"release_models", "release_sam2", "clear"} <= set(calls)
    assert calls[-1] == "prio_below_normal"


def test_interactive_call_keeps_priority_while_job_runs_and_reraises_other_errors(monkeypatch):
    calls = []
    monkeypatch.setattr(S, "cap_cuda_memory_to_dedicated", lambda *a, **k: None)
    monkeypatch.setattr(S, "_set_process_priority", lambda lvl: calls.append(lvl))
    monkeypatch.setattr(S, "_any_job_running", lambda: True)

    def boom():
        raise RuntimeError("shape mismatch")

    try:
        S._interactive_gpu_call(boom)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "shape" in str(exc)
    assert calls == ["normal"]
