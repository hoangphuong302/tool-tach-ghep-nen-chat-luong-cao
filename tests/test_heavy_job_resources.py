import pytest
import torch

import studio_server


def test_vram_fallback_steps_down_from_1080(monkeypatch):
    released = []
    monkeypatch.setattr(studio_server, "release_neural_models", lambda: released.append("neural"))
    monkeypatch.setattr(studio_server, "clear_vram", lambda: released.append("vram"))
    steps = []

    def run(size):
        if size == 1080:
            raise torch.cuda.OutOfMemoryError("out of memory")
        return "ok"

    assert studio_server._matte_with_vram_fallback(run, 1080, lambda a, b: steps.append((a, b))) == ("ok", 720)
    assert steps == [(1080, 720)]
    assert released == ["neural", "vram"]


def test_vram_fallback_full_steps_down_twice(monkeypatch):
    monkeypatch.setattr(studio_server, "release_neural_models", lambda: None)
    monkeypatch.setattr(studio_server, "clear_vram", lambda: None)
    steps = []

    def run(size):
        if size in (-1, 1080):
            raise RuntimeError("CUDA out of memory")
        return "ok"

    assert studio_server._matte_with_vram_fallback(run, -1, lambda a, b: steps.append((a, b))) == ("ok", 720)
    assert steps == [(-1, 1080), (1080, 720)]


def test_vram_fallback_reraises_when_all_sizes_fail(monkeypatch):
    monkeypatch.setattr(studio_server, "release_neural_models", lambda: None)
    monkeypatch.setattr(studio_server, "clear_vram", lambda: None)
    steps = []

    def run(size):
        raise torch.cuda.OutOfMemoryError(f"out of memory at {size}")

    with pytest.raises(torch.cuda.OutOfMemoryError, match="480"):
        studio_server._matte_with_vram_fallback(run, 1080, lambda a, b: steps.append((a, b)))
    assert steps == [(1080, 720), (720, 480)]


def _record_heavy_job_calls(monkeypatch, running):
    calls = []
    monkeypatch.setattr(studio_server, "_set_process_priority", lambda level: calls.append(level))
    for name in ("cap_cuda_memory_to_dedicated", "uncap_cuda_memory", "release_neural_models",
                 "release_sam2_cache", "clear_vram", "_trim_process_working_set"):
        monkeypatch.setattr(studio_server, name, lambda name=name: calls.append(name))
    monkeypatch.setattr(studio_server, "_any_job_running", lambda: running)
    return calls


def test_heavy_job_cleans_up_after_exception(monkeypatch):
    calls = _record_heavy_job_calls(monkeypatch, running=False)
    with pytest.raises(ValueError):
        with studio_server._heavy_job():
            raise ValueError("job failed")
    assert calls == ["normal", "cap_cuda_memory_to_dedicated", "uncap_cuda_memory",
                     "release_neural_models", "release_sam2_cache", "clear_vram",
                     "_trim_process_working_set", "below_normal"]


def test_heavy_job_leaves_resources_to_another_running_job(monkeypatch):
    calls = _record_heavy_job_calls(monkeypatch, running=True)
    with studio_server._heavy_job():
        pass
    # Another session's render/track still needs the models, VRAM cap and normal priority.
    assert calls == ["normal", "cap_cuda_memory_to_dedicated"]
