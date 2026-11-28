"""Download all model weights from official sources (no third-party mirrors)."""
from pathlib import Path
from huggingface_hub import hf_hub_download

M = Path(__file__).resolve().parents[1] / "models"
FILES = [
    ("TMElyralab/MuseTalk", "musetalkV15/musetalk.json", "."),
    ("TMElyralab/MuseTalk", "musetalkV15/unet.pth", "."),
    ("stabilityai/sd-vae-ft-mse", "config.json", "sd-vae"),
    ("stabilityai/sd-vae-ft-mse", "diffusion_pytorch_model.bin", "sd-vae"),
    ("openai/whisper-tiny", "config.json", "whisper"),
    ("openai/whisper-tiny", "pytorch_model.bin", "whisper"),
    ("openai/whisper-tiny", "preprocessor_config.json", "whisper"),
    ("ByteDance/LatentSync", "latentsync_syncnet.pt", "syncnet"),
    ("madebyollin/taesd", "diffusion_pytorch_model.safetensors", "taesd"),
    ("madebyollin/taesd", "config.json", "taesd"),
]
for repo, fname, sub in FILES:
    p = hf_hub_download(repo, fname, local_dir=M / sub)
    print("ok", p)

# Face-parsing BiSeNet (used by MuseTalk blending): upstream hosts it on Google Drive; ResNet18 from pytorch.org.
import subprocess  # noqa: E402

fp = M / "face-parse-bisent"
fp.mkdir(parents=True, exist_ok=True)
if not (fp / "79999_iter.pth").exists():
    subprocess.run(["gdown", "--id", "154JgKpzCPW82qINcVieuPH3fZ2e0P812", "-O", str(fp / "79999_iter.pth")], check=True)
if not (fp / "resnet18-5c106cde.pth").exists():
    subprocess.run(["curl", "-sSfL", "https://download.pytorch.org/models/resnet18-5c106cde.pth", "-o",
                    str(fp / "resnet18-5c106cde.pth")], check=True)
print("ok face-parse-bisent")


# SD-VAE ships only as a pickle .bin; convert once to .safetensors so diffusers loads the safe format
# (no "Defaulting to unsafe serialization" warning, no pickle execution on load).
if not (M / "sd-vae" / "diffusion_pytorch_model.safetensors").exists():
    from diffusers import AutoencoderKL

    AutoencoderKL.from_pretrained(M / "sd-vae").save_pretrained(M / "sd-vae", safe_serialization=True)
    print("ok sd-vae -> safetensors")
