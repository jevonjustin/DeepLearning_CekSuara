"""Pilih 24 file dev B0 untuk diunduh (uji kecocokan aplikasi). Belum mengunduh apa pun.

- 10 bona fide + 10 spoof acak (pandas .sample, random_state=42)
- 2 file terdekat dengan t_low dan 2 file terdekat dengan threshold_eer
  (dari sisa file dev, |skor - batas| terkecil; seri dipecah dengan nama file)

Batas dibaca dari app/levels.json (dev saja).
Output: runs/dev_audio_sample/selection.csv

Jalankan dari root project:
    python scripts/select_dev_audio.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_levels import DEV_SCORES, ROOT, level_of  # noqa: E402

SEED = 42
OUT = ROOT / "runs" / "dev_audio_sample" / "selection.csv"


def main():
    lv = json.load(open(ROOT / "app" / "levels.json", encoding="utf-8"))
    t_low, thr = lv["t_low"], lv["threshold_eer"]
    df = pd.read_csv(DEV_SCORES)

    picks = []
    for lab, name in [(1, "bona fide"), (0, "spoof")]:
        s = df[df.label == lab].sample(10, random_state=SEED)
        picks.append(s.assign(alasan=f"acak {name} (seed {SEED})"))
    chosen = pd.concat(picks)

    for bname, b in [("t_low", t_low), ("threshold_eer", thr)]:
        rest = df[~df.FLAC_FILE_NAME.isin(chosen.FLAC_FILE_NAME)].copy()
        rest["jarak"] = (rest.score - b).abs()
        near = rest.sort_values(["jarak", "FLAC_FILE_NAME"]).head(2).drop(columns="jarak")
        chosen = pd.concat([chosen, near.assign(alasan=f"terdekat dengan {bname} ({b:.6f})")])

    chosen["tingkat_tersimpan"] = [level_of(s, t_low, thr) for s in chosen.score]
    out = chosen[["FLAC_FILE_NAME", "KEY", "label", "ATTACK_LABEL", "CODEC", "score",
                  "tingkat_tersimpan", "alasan"]].rename(columns={"score": "skor_tersimpan"})
    assert len(out) == 24 and out.FLAC_FILE_NAME.is_unique
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    print("tersimpan:", OUT)


if __name__ == "__main__":
    main()
