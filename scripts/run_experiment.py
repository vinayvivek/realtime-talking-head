"""Run one experiment end to end: render test_a (avatar), test_b (avatar), test_a (recon) -> evaluate -> log.

Every experiment uses the same three renders and the same evaluation, so rows in experiments/log.csv are
directly comparable. A variant changes exactly the flags given on the command line.

Examples:
  python scripts/run_experiment.py --exp-id E1 --stage E1 --variant baseline
  python scripts/run_experiment.py --exp-id E2a --stage E2 --variant av_comp_+2 --prompt-offset 2
  python scripts/run_experiment.py --exp-id GT --gt        # ground-truth reference row
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from talkinghead.eval.run_eval import evaluate  # noqa: E402
from talkinghead.infer.offline import (idle_avatar, load_audio_segment, recon_avatar, render,  # noqa: E402
                                       write_audio_clip)
from talkinghead.models.musetalk import MuseTalk, MuseTalkConfig  # noqa: E402
from talkinghead.utils.common import DATA, OUTPUTS, load_yaml, run, seed_everything  # noqa: E402


def gt_clip(seg: dict, out: Path) -> Path:
    P = DATA / "processed" / seg["take"]
    out.parent.mkdir(parents=True, exist_ok=True)
    d = seg["end"] - seg["start"]
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{seg['start']:.3f}", "-t", f"{d:.3f}", "-i", str(P / "video.mp4"),
         "-ss", f"{seg['start']:.3f}", "-t", f"{d:.3f}", "-i", str(P / "audio48k.wav"), "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-crf", "14", "-c:a", "aac", "-shortest", str(out)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", default=None)
    ap.add_argument("--stage", default="")
    ap.add_argument("--variant", default="")
    ap.add_argument("--gt", action="store_true", help="evaluate ground-truth clips instead of rendering")
    ap.add_argument("--decoder", default="sd-vae", choices=["sd-vae", "taesd"])
    ap.add_argument("--taesd-path", default=None, help="fine-tuned TAESD dir (E4d)")
    ap.add_argument("--unet-path", default=None, help="UNet weights (default: pretrained MuseTalk 1.5)")
    ap.add_argument("--lora-path", default=None, help="person-specific LoRA checkpoint (E4), merged at load")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--prompt-offset", type=int, default=0)
    ap.add_argument("--blur-frac", type=float, default=0.05)
    ap.add_argument("--parsing-mode", default="jaw")
    ap.add_argument("--extra-margin", type=int, default=10)
    ap.add_argument("--idle-split", default="idle", help="data.yaml split used as the avatar base frames")
    ap.add_argument("--skip-recon", action="store_true")
    ap.add_argument("--notes", default="")
    ap.add_argument("--from-registry", default=None, help="experiment id in experiments/registry.yaml")
    args = ap.parse_args()
    if args.from_registry:
        reg = load_yaml(ROOT / "experiments" / "registry.yaml")[args.from_registry]
        argv = ["--exp-id", args.from_registry, "--stage", args.from_registry.split(".")[0].rstrip("abcd"),
                "--variant", reg.get("changes", reg["title"]), *map(str, reg.get("args", []))]
        args = ap.parse_args(argv)
    if not args.exp_id:
        ap.error("--exp-id or --from-registry is required")
    seed_everything(0)

    data_cfg = load_yaml(ROOT / "configs" / "data.yaml")
    seg_a, seg_b = data_cfg["splits"]["test_a"][0], data_cfg["splits"]["test_b"][0]
    out_dir = OUTPUTS / "experiments" / args.exp_id
    config = {k: v for k, v in vars(args).items() if k not in ("exp_id", "notes")}

    if args.gt:
        vids = {"test_a": gt_clip(seg_a, out_dir / "test_a.mp4"), "test_b": gt_clip(seg_b, out_dir / "test_b.mp4")}
        evaluate(args.exp_id, args.stage or "E0.5", "ground_truth", vids, config, notes=args.notes)
        return

    cfg = MuseTalkConfig(decoder=args.decoder)
    if args.taesd_path:
        cfg.taesd_path = args.taesd_path
    if args.unet_path:
        cfg.unet_path = args.unet_path
    if args.lora_path:
        cfg.lora_path = args.lora_path
    model = MuseTalk(cfg)
    akw = dict(extra_margin=args.extra_margin, parsing_mode=args.parsing_mode, blur_frac=args.blur_frac)

    av = idle_avatar(model, data_cfg, split=args.idle_split, **akw)

    timings = {}
    vids = {}
    for split, seg in (("test_a", seg_a), ("test_b", seg_b)):
        out = out_dir / f"{split}.mp4"
        aud = write_audio_clip(seg, out.with_suffix(".wav"))
        timings[split] = render(model, av, load_audio_segment(seg), out, batch=args.batch, audio_for_mux=aud,
                                prompt_offset=args.prompt_offset)
        vids[split] = out
    del av
    recon = None
    if not args.skip_recon:
        rav = recon_avatar(model, seg_a, **akw)
        out = out_dir / "test_a_recon.mp4"
        aud = write_audio_clip(seg_a, out.with_suffix(".wav"))
        render(model, rav, load_audio_segment(seg_a), out, batch=args.batch, audio_for_mux=aud, loop=False,
               prompt_offset=args.prompt_offset)
        recon = (out, seg_a["take"], seg_a["start"])
        del rav
    del model
    import torch

    torch.cuda.empty_cache()
    t = timings["test_a"]
    extra = {"fps": t["fps"], "peak_vram_mb": t["peak_vram_mb"],
             **{f"timing_{k}": v for k, v in t.items() if k.endswith("ms_per_frame")}}
    evaluate(args.exp_id, args.stage, args.variant, vids, config, recon=recon, extra=extra, notes=args.notes)


if __name__ == "__main__":
    main()
