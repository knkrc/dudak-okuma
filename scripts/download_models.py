"""Download what the app needs and check that the files are intact.

    python scripts/download_models.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FACE = ("models/face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff")
# Auto-AVSR, LRS2+LRS3+VoxCeleb2+AVSpeech, from the model zoo of github.com/mpc001/auto_avsr
ENGLISH = ("pretrained/vsr_trlrs2lrs3vox2avsp_base.pth", "1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_",
           "fbf7cd70ff1c0e694b3030fb779dbb4570f04e4b841d62f9296c229e94878ddb")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def fetch(name, source, expected):
    path = ROOT / name
    if path.exists() and sha256(path) == expected:
        print(f"ok        {name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"download  {name}")
    part = path.with_suffix(path.suffix + ".part")
    if source.startswith("https://"):
        urllib.request.urlretrieve(source, part)
    else:
        import gdown
        gdown.download(id=source, output=str(part))
    if not part.exists() or sha256(part) != expected:
        part.unlink(missing_ok=True)
        sys.exit(f"{name}: the download is incomplete or has changed. Google Drive limits popular files; try again later.")
    part.replace(path)


if __name__ == "__main__":
    fetch(*FACE)
    fetch(*ENGLISH)
    print("Ready. Start the app with: python -m dudakoku.app")
