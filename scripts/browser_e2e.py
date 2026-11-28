"""Real-browser end-to-end test of the demo page (the exact index.html JS, not a re-implementation).

Headless Chrome with a FAKE MICROPHONE that plays a WAV file (Chrome's --use-file-for-fake-audio-capture),
page opened with ?auto=mic so the real mic code path starts by itself. Page state is sampled once per second
over the Chrome DevTools Protocol from window.__th (sockets opened, frames drawn, live vs idle, speech flag).

Pass criteria:
  - exactly ONE WebSocket opened while streaming (the bug was two -> interleaved idle/live frames at ~48 fps)
  - drawn frame rate during streaming ~25 fps (not ~50)
  - live (generated) frames are drawn and the speech dot is on for a meaningful fraction of them
Uses a throwaway Chrome profile (does not touch the user's browser profile).

Usage: python scripts/browser_e2e.py [--seconds 20]   (server must be running on 127.0.0.1:8000)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import websockets  # noqa: E402

from talkinghead.utils.common import run  # noqa: E402

JS = ("JSON.stringify(Object.assign({}, window.__th, {fps: document.getElementById('fps').textContent, "
      "status: document.getElementById('status').textContent, "
      "dot: document.getElementById('speech').classList.contains('on')}))")


async def _call(cdp, mid: int, method: str, params: dict) -> dict:
    await cdp.send(json.dumps({"id": mid, "method": method, "params": params}))
    while True:
        msg = json.loads(await cdp.recv())
        if msg.get("id") == mid:
            return msg


async def sample(ws_url: str, seconds: int, attach_file: str | None = None) -> list[dict]:
    out = []
    async with websockets.connect(ws_url, max_size=2**24) as cdp:
        if attach_file:  # exactly what a user's file pick does: sets input.files and fires `change`
            await asyncio.sleep(2.0)
            doc = await _call(cdp, 9001, "DOM.getDocument", {})
            node = await _call(cdp, 9002, "DOM.querySelector",
                               {"nodeId": doc["result"]["root"]["nodeId"], "selector": "#file"})
            await _call(cdp, 9003, "DOM.setFileInputFiles",
                        {"files": [attach_file], "nodeId": node["result"]["nodeId"]})
        for k in range(seconds):
            msg = await _call(cdp, k + 1, "Runtime.evaluate", {"expression": JS})
            val = msg.get("result", {}).get("result", {}).get("value")
            if val:
                out.append({"t": k, **json.loads(val)})
                print(out[-1], flush=True)
            await asyncio.sleep(1.0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--port", type=int, default=9222)
    ap.add_argument("--mode", choices=["mic", "file"], default="mic")
    args = ap.parse_args()
    wav = ROOT / "outputs" / "stream" / "fake_mic.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-v", "error", "-ss", "13", "-t", "30", "-i",
         str(ROOT / "data" / "processed" / "speech30" / "audio48k.wav"), "-ac", "1", "-ar", "48000",
         "-c:a", "pcm_s16le", str(wav)])
    profile = tempfile.mkdtemp(prefix="chrome_e2e_")
    chrome = subprocess.Popen([
        "google-chrome", "--headless=new", f"--remote-debugging-port={args.port}", f"--user-data-dir={profile}",
        "--no-first-run", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-audio-capture={wav}", "--autoplay-policy=no-user-gesture-required",
        "http://127.0.0.1:8000/" + ("?auto=mic" if args.mode == "mic" else "")],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                pages = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{args.port}/json").read())
                page = next(p for p in pages if p.get("type") == "page" and "8000" in p.get("url", ""))
                break
            except Exception:
                time.sleep(0.2)
        else:
            print("FAIL: Chrome did not come up")
            return 1
        s = asyncio.run(sample(page["webSocketDebuggerUrl"], args.seconds,
                               attach_file=str(wav) if args.mode == "file" else None))
    finally:
        chrome.terminate()
        chrome.wait(timeout=10)
        shutil.rmtree(profile, ignore_errors=True)

    streaming = [x for x in s if x["status"].startswith("streaming")]
    if len(streaming) < 3:
        print("FAIL: page never entered streaming state")
        return 1
    a, b = streaming[1], streaming[-1]  # skip the first second (pipeline fill)
    dt = b["t"] - a["t"]
    rate = (b["drawn"] - a["drawn"]) / dt
    live_rate = (b["live"] - a["live"]) / dt
    speech_frac = (b["speechOn"] - a["speechOn"]) / max(1, b["live"] - a["live"])
    checks = {
        "one socket while streaming": b["sockets"] == 1,
        "drawn ~25 fps (20-30)": 20 <= rate <= 30,
        "drawn frames are live, not idle": live_rate >= 20,
        "speech dot on for >30% of live frames": speech_frac > 0.3,
    }
    print(json.dumps({"sockets": b["sockets"], "drawn_fps": round(rate, 1), "live_fps": round(live_rate, 1),
                      "speech_frac": round(speech_frac, 2)}))
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
