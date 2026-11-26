"""End-to-end test of the WebSocket demo server (what the browser client does, scripted).

Checks:
  1. idle frames stream on connect before any audio (frame idx 0xFFFFFFFF)
  2. a chunk > 500 ms is rejected with an error message
  3. test audio streamed in `chunk_ms` chunks at real-time pace -> frames arrive progressively; server stats returned
  4. received frames are written with the sent audio -> outputs/stream/ws_e2e.mp4 (scored with LSE by the caller)
Client-side timing: time from first audio chunk sent to first speech frame received, and receive FPS.

Usage: python scripts/ws_client_test.py [--url ws://127.0.0.1:8000/ws] [--chunk-ms 100]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import websockets  # noqa: E402

from talkinghead.infer.offline import load_audio_segment  # noqa: E402
from talkinghead.utils.common import load_yaml  # noqa: E402
from talkinghead.utils.media import VideoWriter, mux_audio  # noqa: E402

IDLE = 0xFFFFFFFF


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--chunk-ms", type=int, default=100)
    ap.add_argument("--idle-s", type=float, default=1.0)
    args = ap.parse_args()
    ok = True
    wav = load_audio_segment(load_yaml(ROOT / "configs" / "data.yaml")["splits"]["test_a"][0])
    pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
    n = 16 * args.chunk_ms
    frames: dict[int, np.ndarray] = {}
    times: dict[int, float] = {}
    idle_frames = 0
    stats: dict = {}
    errors: list[str] = []

    async with websockets.connect(args.url, max_size=2**24) as ws:
        # 1. idle before audio
        t_end = time.perf_counter() + args.idle_s
        while time.perf_counter() < t_end:
            msg = await asyncio.wait_for(ws.recv(), timeout=5)
            if isinstance(msg, bytes) and struct.unpack("<I", msg[:4])[0] == IDLE:
                idle_frames += 1
        idle_fps = idle_frames / args.idle_s
        print(f"[1] idle-on-connect: {idle_frames} idle frames in {args.idle_s:.1f}s ({idle_fps:.1f} fps)")
        ok &= idle_fps > 15

        # 2. oversize chunk rejected (600 ms)
        await ws.send(np.zeros(16 * 600, np.int16).tobytes())

        async def receiver():
            nonlocal stats
            while True:
                msg = await ws.recv()
                if isinstance(msg, str):
                    m = json.loads(msg)
                    if m.get("type") == "error":
                        errors.append(m["msg"])
                    elif m.get("type") == "stats":
                        stats = m
                        return
                    continue
                idx, _flags = struct.unpack("<II", msg[:8])
                if idx == IDLE:
                    continue
                times[idx] = time.perf_counter()
                frames[idx] = cv2.imdecode(np.frombuffer(msg[8:], np.uint8), cv2.IMREAD_COLOR)

        rx = asyncio.create_task(receiver())
        # 3. real-time paced streaming
        t0 = time.perf_counter()
        for k, s in enumerate(range(0, len(pcm), n)):
            delay = t0 + (k + 1) * args.chunk_ms / 1000 - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            if k == 0:
                t_first_send = time.perf_counter()
            await ws.send(pcm[s: s + n].tobytes())
        await ws.send(json.dumps({"type": "end"}))
        await asyncio.wait_for(rx, timeout=60)

    print(f"[2] oversize chunk rejected: {bool(errors)} {errors[:1]}")
    ok &= bool(errors)
    got = sorted(frames)
    expected = len(pcm) // 640
    first = min(times.values())
    span = max(times.values()) - first
    print(f"[3] frames received {len(got)}/{expected}; contiguous={got == list(range(len(got)))}; "
          f"client TTFF {1000 * (first - t_first_send):.0f} ms; receive fps {(len(got) - 1) / span:.1f}")
    print(f"    server stats: " + json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in stats.items()
                                              if k in ('ttff_ms', 'sustained_fps', 'frame_latency_ms_p50',
                                                       'frame_latency_ms_p95', 'generated', 'idle')}))
    ok &= len(got) >= expected - 2 and got == list(range(len(got)))

    out = ROOT / "outputs" / "stream" / "ws_e2e.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".noaudio.mp4")
    h, w = frames[got[0]].shape[:2]
    vw = VideoWriter(tmp, (w, h))
    for i in got:
        vw.write(frames[i])
    vw.close()
    sf.write(out.with_suffix(".wav"), wav, 16000)
    mux_audio(tmp, out.with_suffix(".wav"), out)
    tmp.unlink()
    print(f"[4] wrote {out}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
