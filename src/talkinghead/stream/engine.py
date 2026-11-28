"""Streaming talking-head engine: audio chunks (<= 500 ms) in, video frames out progressively.

Timeline (frame i covers audio [i*40ms, (i+1)*40ms)):
  * MuseTalk's audio window for frame i spans whisper frames [2i-4, 2i+6) = [t_i - 80 ms, t_i + 120 ms).
  * Whisper's encoder is bidirectional, so features near the end of the received audio are computed without
    right context. `lookahead_ms` (>= 120) is how much audio beyond t_i must have ARRIVED before frame i is
    generated. Larger lookahead = features closer to offline = better sync, but higher latency (measured, E3c).
  * Rolling Whisper window: the most recent `window_s` seconds of audio are re-encoded per GPU step.
Idle / silence:
  * webrtcvad per 20 ms, aggregated per 40 ms frame, with pre-roll and hangover. Frames outside speech skip
    inference entirely and show the untouched idle base frame; a short alpha ramp crossfades the mouth region.
Threading:
  * push_audio() is called by the transport (WebSocket / file feeder) at real-time pace.
  * one worker thread does Whisper + UNet + decode + compose and calls `on_frame(idx, frame_bgr, info)`.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from einops import rearrange

from ..infer.avatar import Avatar
from ..models.musetalk import AUDIO_FPS, MuseTalk
from ..utils.common import get_logger

log = get_logger("stream")
SR = 16000
FPS = 25
SPF = SR // FPS  # 640 samples per video frame


@dataclass
class StreamConfig:
    lookahead_ms: int = 120        # (E3c-selected) audio beyond frame start that must have arrived (>= 120 ms window edge)
    window_s: float = 8.0          # rolling Whisper context
    max_batch: int = 8             # frames per GPU call
    vad_mode: int = 2              # webrtcvad aggressiveness 0..3
    vad_preroll: int = 2           # frames of speech state before detected onset
    vad_hangover: int = 6          # frames kept as speech after last voiced frame (240 ms)
    ramp_frames: int = 3           # crossfade length between idle and generated mouth
    idle_mode: str = "real"        # (E2e, user A/B) silence: "real" = untouched idle frame (no inference) | "generate" = keep
                                   # generating from the (silent) audio so mouth texture never switches (E2e)
    prompt_offset: int = 0         # same meaning as offline render (E2a)
    vad_energy_floor: float = 1e-4 # below this mean power a frame is silence regardless of VAD


@dataclass
class StreamStats:
    t_first_chunk: float | None = None
    t_first_frame: float | None = None
    emit_times: list = field(default_factory=list)
    ready_times: list = field(default_factory=list)  # when frame i's audio (incl. lookahead) had arrived
    generated: int = 0
    idle: int = 0
    gpu_ms: list = field(default_factory=list)


class StreamEngine:
    def __init__(self, model: MuseTalk, avatar: Avatar, cfg: StreamConfig | None = None, on_frame=None):
        import webrtcvad

        self.m, self.av, self.cfg = model, avatar, cfg or StreamConfig()
        if not hasattr(avatar, "_fast"):
            avatar.prepare_fast()
        self.on_frame = on_frame or (lambda i, f, info: None)
        self.vad = webrtcvad.Vad(self.cfg.vad_mode)
        self.audio = np.zeros(0, np.float32)
        self.arrival: list[tuple[int, float]] = []  # (total samples, wallclock) at each push
        self.lock = threading.Condition()
        self.ended = False
        self.next_frame = 0
        self.speech_flags: list[bool] = []
        self.mix = 0.0
        self.stats = StreamStats()
        self.worker = threading.Thread(target=self._run, daemon=True)

    # ------------------------------------------------------------------ transport side
    def start(self) -> None:
        self.worker.start()

    def push_audio(self, pcm: np.ndarray) -> None:
        """pcm: float32 mono 16 kHz in [-1, 1] (any length <= 500 ms per call by contract)."""
        now = time.perf_counter()
        with self.lock:
            if self.stats.t_first_chunk is None:
                self.stats.t_first_chunk = now
            self.audio = np.concatenate([self.audio, pcm.astype(np.float32)])
            self.arrival.append((len(self.audio), now))
            self.lock.notify()

    def end(self) -> None:
        with self.lock:
            self.ended = True
            self.lock.notify()

    def join(self, timeout: float | None = None) -> None:
        self.worker.join(timeout)

    # ------------------------------------------------------------------ helpers
    def _frames_ready(self, n_samples: int) -> int:
        """Number of frames whose audio + lookahead has fully arrived."""
        if self.ended:
            return n_samples // SPF
        avail = n_samples - int(self.cfg.lookahead_ms * SR / 1000)
        return max(0, avail // SPF)

    def _arrival_time(self, sample_idx: int) -> float:
        for n, t in self.arrival:
            if n >= sample_idx:
                return t
        return self.arrival[-1][1]

    def _vad_frame(self, i: int, audio: np.ndarray) -> bool:
        seg = audio[i * SPF:(i + 1) * SPF]
        if len(seg) < SPF or float(np.mean(seg ** 2)) < self.cfg.vad_energy_floor:
            return False
        pcm16 = (np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes()
        return self.vad.is_speech(pcm16[:640], SR) or self.vad.is_speech(pcm16[640:], SR)

    def _speech_state(self, i: int) -> bool:
        """Speech if any raw VAD flag in [i - hangover, i + preroll] (preroll uses lookahead audio)."""
        lo, hi = max(0, i - self.cfg.vad_hangover), min(len(self.speech_flags) - 1, i + self.cfg.vad_preroll)
        return any(self.speech_flags[lo: hi + 1])

    @torch.no_grad()
    def _prompts(self, audio: np.ndarray, frames: list[int]) -> torch.Tensor:
        """Whisper features for `frames` from a rolling window ending at the current audio end."""
        end = len(audio)
        start = max(0, end - int(self.cfg.window_s * SR))
        start -= start % SPF  # align window start to a video-frame boundary
        mel = self.m.feature_extractor(audio[start:end], return_tensors="pt", sampling_rate=SR).input_features
        hs = self.m.whisper(mel.to(self.m.device, self.m.dtype), output_hidden_states=True).hidden_states
        h = torch.stack(hs, dim=2)[0]                     # (1500, 5, 384), whisper frame k <-> start + k*20ms
        valid = (end - start) * AUDIO_FPS // SR
        h = h[:valid]
        pad = torch.zeros(4, *h.shape[1:], device=h.device, dtype=h.dtype)
        h = torch.cat([pad, h, pad, pad], dim=0)          # zero padding at edges, as upstream
        base = (start // SPF)                             # first frame index inside the window
        clips = []
        for i in frames:
            j = 2 * (i - base)                            # local whisper index of frame start
            clips.append(h[j: j + 10])                    # = global [2i-4, 2i+6) after the 4-frame left pad
        return rearrange(torch.stack(clips), "t c h w -> t (c h) w")

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        cfg = self.cfg
        while True:
            with self.lock:
                while not self.ended and self._frames_ready(len(self.audio)) <= self.next_frame:
                    self.lock.wait(0.05)
                audio = self.audio.copy()
                ready = self._frames_ready(len(audio))
                if self.ended and self.next_frame >= ready:
                    break
            # VAD flags for all frames that now have audio
            while len(self.speech_flags) < len(audio) // SPF:
                self.speech_flags.append(self._vad_frame(len(self.speech_flags), audio))
            todo = list(range(self.next_frame, min(ready, self.next_frame + cfg.max_batch)))
            speech = [self._speech_state(i) for i in todo]
            faces: dict[int, np.ndarray] = {}
            if cfg.idle_mode == "generate":
                speech = [True] * len(todo)  # always generate; VAD flags still reported via on_frame info
                raw_speech = [self._speech_state(i) for i in todo]
            else:
                raw_speech = speech
            gen = [i for i, s in zip(todo, speech) if s or self.mix > 0]
            if gen:
                t0 = time.perf_counter()
                pidx = [max(0, i - cfg.prompt_offset) for i in gen]
                prompts = self._prompts(audio, pidx)
                lat = self.av.latents[[self.av.cycle_index(i) for i in gen]]
                pred = self.m.generate(lat, prompts)
                for i, f in zip(gen, self.m.decode(pred)):
                    faces[i] = f
                self.stats.gpu_ms.append((time.perf_counter() - t0) * 1000 / len(gen))
            for i, s, vad in zip(todo, speech, raw_speech):
                target = 1.0 if s else 0.0
                step = 1.0 / max(1, cfg.ramp_frames)
                self.mix = min(target, self.mix + step) if target > self.mix else max(target, self.mix - step)
                frame = self.av.compose_fast(i, faces.get(i), self.mix)
                now = time.perf_counter()
                if self.stats.t_first_frame is None:
                    self.stats.t_first_frame = now
                self.stats.emit_times.append(now)
                need = min(len(audio), (i + 1) * SPF + int(cfg.lookahead_ms * SR / 1000))
                self.stats.ready_times.append(self._arrival_time(need))
                if i in faces and self.mix > 0:
                    self.stats.generated += 1
                else:
                    self.stats.idle += 1
                self.on_frame(i, frame, {"speech": vad, "mix": self.mix, "generated": i in faces and self.mix > 0})
            self.next_frame = todo[-1] + 1

    def summary(self) -> dict:
        s = self.stats
        em, rd = np.array(s.emit_times), np.array(s.ready_times)
        lat = (em - rd) * 1000
        n = len(em)
        dur = em[-1] - em[0] if n > 1 else math.nan
        return {
            "frames": n, "generated": s.generated, "idle": s.idle,
            "ttff_ms": (s.t_first_frame - s.t_first_chunk) * 1000 if s.t_first_frame else None,
            "sustained_fps": (n - 1) / dur if n > 1 else None,
            "frame_latency_ms_p50": float(np.percentile(lat, 50)), "frame_latency_ms_p95": float(np.percentile(lat, 95)),
            "frame_latency_ms_max": float(lat.max()),
            "gpu_ms_per_generated_frame_p50": float(np.median(s.gpu_ms)) if s.gpu_ms else None,
            "lookahead_ms": self.cfg.lookahead_ms, "max_batch": self.cfg.max_batch,
        }
