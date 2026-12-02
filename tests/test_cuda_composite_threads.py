from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import src.relight_harmonizer as RH


@pytest.mark.skipif(not RH._has_cuda(), reason="needs CUDA")
def test_parallel_render_threads_never_fall_back_to_cpu_on_cold_grain_tiles():
    """Regression (02/12/2026): render threads raced on the lazily built CUDA grain tiles; a thread saw
    the luma tile set while the chroma tile was still None, crashed, and that frame silently fell back to
    the darker CPU path -> visible flicker on scattered frames."""
    rng = np.random.default_rng(0)
    h, w = 720, 640
    fg = rng.integers(90, 200, (h, w, 3), dtype=np.uint8)
    bg = rng.integers(40, 220, (h, w, 3), dtype=np.uint8)
    alpha = np.zeros((h, w), np.float32)
    alpha[100:620, 120:520] = 1.0
    cfg = RH.RelightConfig(grain_match=1.0, unified_harmonize_strength=0.65, pass3_aa_and_restore=False)
    for _ in range(3):
        RH._GRAIN_TILE_CUDA = None
        RH._GRAIN_TILE_CHROMA_CUDA = None
        mark = len(RH.CUDA_FALLBACK_LOG)
        with ThreadPoolExecutor(8) as ex:
            outs = list(ex.map(lambda i: RH.composite_with_relighting(fg, alpha, bg, cfg=cfg, frame_idx=i), range(16)))
        assert len(RH.CUDA_FALLBACK_LOG) == mark, RH.CUDA_FALLBACK_LOG[mark:]
        assert all(o.shape == fg.shape for o in outs)
