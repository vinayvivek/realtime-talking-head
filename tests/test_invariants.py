"""Invariants the pipeline relies on. CPU-only unless marked `gpu`.

Run: PYTHONPATH=src .venv/bin/pytest -q tests            (add -m "not gpu" to skip GPU tests)
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from talkinghead.data.faces import interpolate_missing, mouth_openness, musetalk_box
from talkinghead.infer.avatar import Avatar, expanded_box


def _avatar(n: int) -> Avatar:
    return Avatar(frames=np.zeros((n, 8, 8, 3), np.uint8), boxes=np.zeros((n, 4), int),
                  crops=np.zeros((n, 1, 1, 3), np.uint8), latents=None)


def test_pingpong_cycle_has_no_jumps():
    av = _avatar(7)
    seq = [av.cycle_index(i) for i in range(50)]
    assert set(seq) == set(range(7))
    assert all(abs(a - b) <= 1 for a, b in zip(seq, seq[1:])), "ping-pong loop must never jump"


def test_musetalk_box_rule_matches_upstream():
    lm = np.zeros((68, 2), np.float32)
    lm[:, 0] = np.linspace(100, 300, 68)
    lm[:, 1] = 200
    lm[29] = [200, 250]   # nose landmark
    lm[8] = [200, 400]    # chin (max y)
    x1, y1, x2, y2 = musetalk_box(lm)
    assert (x1, x2, y2) == (100, 300, 400)
    assert y1 == 250 - (400 - 250)  # symmetric about the nose landmark


def test_mouth_openness_scale_invariant():
    rng = np.random.default_rng(0)
    lm = rng.uniform(0, 100, (68, 2)).astype(np.float32)
    assert np.isclose(mouth_openness(lm), mouth_openness(lm * 3.0), rtol=1e-5)


def test_interpolate_missing_linear():
    a = np.array([[0.0], [0.0], [2.0]])
    out = interpolate_missing(a, np.array([True, False, True]))
    assert out[1, 0] == pytest.approx(1.0)


def test_expanded_box_square_and_centered():
    b = expanded_box(np.array([100, 100, 200, 300]), 1.5)
    assert b[2] - b[0] == b[3] - b[1]
    assert (b[0] + b[2]) // 2 == 150 and (b[1] + b[3]) // 2 == 200


def test_bce_rewrite_equals_bce_for_target_one():
    cos = torch.tensor([0.2, 0.7, 0.999])
    ref = torch.nn.functional.binary_cross_entropy(cos, torch.ones_like(cos))
    assert torch.allclose(-torch.log(cos).mean(), ref, atol=1e-6)


@pytest.mark.gpu
def test_streaming_prompts_equal_offline_when_full_context():
    """With the whole clip inside one Whisper window and the stream ended, streaming features == offline."""
    from talkinghead.models.musetalk import MuseTalk, MuseTalkConfig
    from talkinghead.stream.engine import SR, StreamConfig, StreamEngine

    if not torch.cuda.is_available():
        pytest.skip("needs GPU")
    m = MuseTalk(MuseTalkConfig(decoder="taesd"), load_unet=False)
    rng = np.random.default_rng(0)
    wav = (rng.standard_normal(4 * SR) * 0.1).astype(np.float32)
    offline = m.audio_prompts(wav)
    eng = StreamEngine.__new__(StreamEngine)
    eng.m, eng.cfg = m, StreamConfig(window_s=30.0)
    stream = eng._prompts(wav, list(range(len(offline))))
    assert torch.allclose(offline.float(), stream.float(), atol=1e-2)
