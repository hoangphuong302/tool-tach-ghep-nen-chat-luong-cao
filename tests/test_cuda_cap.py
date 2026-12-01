from __future__ import annotations

import pytest
import torch

from src.neural_matting import cap_cuda_memory_to_dedicated, uncap_cuda_memory

MIB = 2**20


def test_cap_cuda_memory_computes_fraction_and_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[float] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (5_000 * MIB, 8_000 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 1_000 * MIB)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda frac: recorded.append(frac))

    cap_mb = cap_cuda_memory_to_dedicated()

    assert recorded == [(1000 + 5000 - 700) / 8000]
    assert cap_mb == pytest.approx(5300, abs=1)


def test_cap_cuda_memory_big_margin_clamps_to_min_fraction(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[float] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (5_000 * MIB, 8_000 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 1_000 * MIB)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda frac: recorded.append(frac))

    cap_mb = cap_cuda_memory_to_dedicated(margin_mb=7_000)

    assert recorded == [0.10]
    assert cap_mb == pytest.approx(800, abs=1)


def test_uncap_cuda_memory_records_one(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[float] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda frac: recorded.append(frac))

    uncap_cuda_memory()

    assert recorded == [1.0]


def test_cuda_unavailable_returns_none_and_records_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[float] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda frac: recorded.append(frac))

    assert cap_cuda_memory_to_dedicated() is None
    uncap_cuda_memory()
    assert recorded == []
