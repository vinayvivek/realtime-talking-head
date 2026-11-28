"""WebSocket demo server.

  GET  /            browser client (static/index.html): mic or file -> audio chunks; frames <- JPEG
  WS   /ws          binary in : int16 PCM, 16 kHz mono, <= 500 ms per message (larger -> rejected)
                    text   in : {"type":"end"} to finish the utterance stream
                    binary out: 8-byte header [uint32 frame_idx][uint32 flags] + JPEG bytes
                    text   out: {"type":"stats", ...} when the stream ends (TTFF, FPS, latency)
  Before the first audio chunk the idle loop is streamed at 25 fps, so the face is alive on connect.

Run:  python -m talkinghead.stream.server --lora ckpt/E4a/lora_best.pt     (then open http://localhost:8000)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import struct
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from ..utils.common import get_logger
from .bench import build, warmup
from .engine import SR, StreamConfig, StreamEngine

log = get_logger("server")
STATIC = Path(__file__).parent / "static"
MAX_CHUNK_SAMPLES = SR // 2  # 500 ms contract
MAX_AHEAD_S = 1.0             # audio may lead the wall clock by at most this much (real-time guard)
FRAME_PERIOD = 1 / 25

# A browser tab closing or reloading mid-stream surfaces as one of these, depending on which side notices first
# (receive -> WebSocketDisconnect; send -> uvicorn ClientDisconnected (OSError) / websockets ConnectionClosed /
# Starlette RuntimeError "after sending 'websocket.close'"). All mean "client went away", not a server fault.
try:
    from websockets.exceptions import ConnectionClosed
except ImportError:  # pragma: no cover
    ConnectionClosed = OSError  # type: ignore[assignment,misc]
CLIENT_GONE = (WebSocketDisconnect, ConnectionClosed, OSError, RuntimeError)

app = FastAPI()
STATE: dict = {"sessions": 0, "next_id": 0}


def jpeg(frame: np.ndarray, q: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, q])
    assert ok
    return buf.tobytes()


@app.get("/")
async def index() -> HTMLResponse:
    return HTMLResponse((STATIC / "index.html").read_text())


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    STATE["next_id"] += 1
    sid = STATE["next_id"]
    STATE["sessions"] += 1
    log.info(f"session {sid} opened (active sessions: {STATE['sessions']})")
    if STATE["sessions"] > 1:
        log.warning("more than one active session: frames from several sessions share one GPU")
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue(maxsize=256)
    model, av = STATE["model"], STATE["avatar"]

    def on_frame(i: int, frame: np.ndarray, info: dict) -> None:  # called from the engine worker thread
        payload = struct.pack("<II", i, 1 if info["speech"] else 0) + jpeg(frame)
        try:
            loop.call_soon_threadsafe(out_q.put_nowait, payload)
        except RuntimeError:  # event loop already closed (server shutting down): drop the frame
            pass

    engine = StreamEngine(model, av, StreamConfig(**STATE["stream_cfg"]), on_frame=on_frame)
    started = asyncio.Event()

    async def idle_until_audio() -> None:
        k = 0
        try:
            while not started.is_set():
                await ws.send_bytes(struct.pack("<II", 0xFFFFFFFF, 0) + jpeg(av.compose_fast(k, None)))
                k += 1
                await asyncio.sleep(FRAME_PERIOD)
        except CLIENT_GONE:
            pass  # the receive loop sees the disconnect and closes the session

    async def sender() -> None:
        try:
            while True:
                payload = await out_q.get()
                if payload is None:
                    return
                await ws.send_bytes(payload)
        except CLIENT_GONE:
            pass

    t_audio0, audio_s, dropped = 0.0, 0.0, 0
    idle_task = asyncio.create_task(idle_until_audio())
    send_task = asyncio.create_task(sender())
    try:
        while True:
            msg = await ws.receive()
            if msg.get("bytes") is not None:
                pcm = np.frombuffer(msg["bytes"], np.int16)
                if len(pcm) > MAX_CHUNK_SAMPLES:
                    await ws.send_text(json.dumps({"type": "error", "msg": "chunk > 500 ms"}))
                    continue
                now = loop.time()
                if not started.is_set():
                    started.set()
                    engine.start()
                    t_audio0, audio_s = now, 0.0
                    log.info(f"session {sid}: audio stream started")
                # real-time guard: a session may not deliver audio more than 1 s ahead of the wall clock
                # (e.g. two sources pushing into one session) - that would only build backlog latency
                if audio_s + len(pcm) / SR > (now - t_audio0) + MAX_AHEAD_S:
                    dropped += 1
                    if dropped == 1:
                        log.warning(f"session {sid}: audio arriving faster than real time - dropping chunks")
                        await ws.send_text(json.dumps({"type": "error", "msg": "audio faster than real time"}))
                    continue
                audio_s += len(pcm) / SR
                engine.push_audio(pcm.astype(np.float32) / 32768.0)
            elif msg.get("text"):
                if json.loads(msg["text"]).get("type") == "end":
                    break
            elif msg.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect()
        engine.end()
        await asyncio.to_thread(engine.join)
        await out_q.put(None)
        await send_task
        summ = engine.summary()
        await ws.send_text(json.dumps({"type": "stats", **summ}))
        log.info(f"session {sid}: stream done " + json.dumps({k: round(v, 1) if isinstance(v, float) else v
                                                              for k, v in summ.items() if k in (
            "frames", "generated", "idle", "ttff_ms", "sustained_fps", "frame_latency_ms_p95")}))
    except CLIENT_GONE:
        engine.end()  # client closed or reloaded the page mid-stream: normal, not an error
    except asyncio.CancelledError:
        engine.end()  # server shutting down (Ctrl+C) with this client still connected
        raise
    finally:
        STATE["sessions"] -= 1
        log.info(f"session {sid} closed (active sessions: {STATE['sessions']})")
        started.set()
        idle_task.cancel()
        send_task.cancel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder", default="taesd")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--idle-split", default="idle_curated")
    ap.add_argument("--lookahead-ms", type=int, default=120)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--prompt-offset", type=int, default=0)
    ap.add_argument("--idle-mode", choices=["real", "generate"], default="real",
                    help="silence inside a stream: real idle footage (sharp, small texture pop at switches) or "
                         "generated (no pop, uniformly softer, +34 ms) - see docs E2e")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    model, av = build(args.decoder, args.lora, args.idle_split)
    warmup(model, av, args.max_batch)
    STATE.update(model=model, avatar=av, stream_cfg={"lookahead_ms": args.lookahead_ms, "max_batch": args.max_batch,
                                                     "prompt_offset": args.prompt_offset,
                                                     "idle_mode": args.idle_mode})
    log.info(f"ready on http://{args.host}:{args.port}  (idle_mode={args.idle_mode})")
    try:
        # graceful-shutdown timeout: Ctrl+C with a browser still connected exits in <= 2 s instead of hanging
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=2)
    except KeyboardInterrupt:
        pass
    log.info("server stopped")


if __name__ == "__main__":
    main()
