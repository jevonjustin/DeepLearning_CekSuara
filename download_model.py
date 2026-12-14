"""Unduh model B0 dari Hugging Face ke app/model/ dan periksa SHA-256.

Jalankan dari root repo:  python download_model.py
"""
import hashlib
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "jevonjustin/DeepLearning_CekSuara"
APP_DIR = Path(__file__).resolve().parent / "app"
MODEL_DIR = APP_DIR / "model"
# (nama di repo HF, nama di app/model/, SHA-256)
FILES = [
    ("best.pth", "b0_epoch13_best.pth",
     "4ea52cc6df78d37dd8da99e4db33524c1f8af50c56fb894294340c2b19c53766"),
    ("AASIST_ASVspoof5.conf", "AASIST_ASVspoof5.conf",
     "b9556f787ce28dc2929b20625a2c7a1a68e7cfa66460f1377d318efc01cb00a3"),
    ("levels.json", "levels.json",
     "cd1f6d409315009e20e80a8e49e6cb3be432ae3634d06048a075375aa374bc41"),
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    downloaded = []
    for remote, local, expected in FILES:
        src = Path(hf_hub_download(REPO_ID, remote))
        actual = sha256(src)
        if actual != expected:
            sys.exit(f"BERHENTI: SHA-256 {remote} tidak cocok.\n  diharapkan {expected}\n  didapat    {actual}\n"
                     "Tidak ada file yang disalin ke app/model/.")
        downloaded.append((src, local))

    levels = next(src for src, local in downloaded if local == "levels.json")
    if sha256(levels) != sha256(APP_DIR / "levels.json"):
        sys.exit("BERHENTI: levels.json dari Hugging Face berbeda dengan app/levels.json (SHA-256).\n"
                 "Batas tingkat di aplikasi dan di repo model harus identik. Tidak ada file yang disalin.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for src, local in downloaded:
        shutil.copyfile(src, MODEL_DIR / local)
        print("ok", f"app/model/{local}")
    print("Selesai. Jalankan:  python app/app.py")


if __name__ == "__main__":
    main()
