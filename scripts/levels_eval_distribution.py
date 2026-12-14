"""Sebaran tingkat aplikasi (aman / ragu / curiga) pada EVAL B0, KHUSUS untuk report.

PENTING: eval TIDAK dipakai untuk menentukan batas. Batas dibaca dari app/levels.json
yang sudah dibekukan (dihitung hanya dari dev oleh scripts/compute_levels.py).
Script ini tidak menulis ke app/levels.json.

Output: runs/analysis_levels/levels_eval_distribution.csv (+ baris dev sebagai pembanding)

Jalankan dari root project:
    python scripts/levels_eval_distribution.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_levels import B0, LEVELS, ROOT, distribution, level_of, rel  # noqa: E402

LEVELS_JSON = ROOT / "app" / "levels.json"
EVAL_SCORES = B0 / "runs" / "B0_aasist_baseline" / "final" / "scores_eval.csv"
DEV_SCORES = B0 / "runs" / "B0_aasist_baseline" / "final" / "scores_dev.csv"
OUT_DIR = ROOT / "runs" / "analysis_levels"


def main():
    lv = json.load(open(LEVELS_JSON, encoding="utf-8"))
    t_low, thr = lv["t_low"], lv["threshold_eer"]
    sha = hashlib.sha256(LEVELS_JSON.read_bytes()).hexdigest()

    rows = []
    for split, path in [("dev", DEV_SCORES), ("eval", EVAL_SCORES)]:
        df = pd.read_csv(path)
        assert ((df["KEY"] == "bonafide") == (df["label"] == 1)).all()
        dist = distribution(df.label, [level_of(s, t_low, thr) for s in df.score])
        for name in LEVELS:
            d = dist[name]
            rows.append({
                "split": split,
                "peran": ("menentukan batas" if split == "dev"
                          else "HANYA laporan; eval TIDAK dipakai untuk menentukan batas"),
                "tingkat": name,
                "n": d["n"], "n_bona": d["n_bona"], "n_spoof": d["n_spoof"],
                "persen_dari_semua": d["persen_dari_semua"],
                "isi_bona_%": round(100 * d["proporsi_bona_dalam_tingkat"], 2) if d["n"] else None,
                "isi_spoof_%": round(100 * d["proporsi_spoof_dalam_tingkat"], 2) if d["n"] else None,
                "bona_yang_masuk_sini_%": d["persen_bona_yang_masuk_sini"],
                "spoof_yang_masuk_sini_%": d["persen_spoof_yang_masuk_sini"],
                "t_low": t_low, "threshold_eer": thr,
                "sumber_skor": rel(path),
                "sumber_batas": f"{rel(LEVELS_JSON)} (sha256 {sha[:12]}, dari dev saja)",
            })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "levels_eval_distribution.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows)[["split", "tingkat", "n", "n_bona", "n_spoof", "isi_bona_%", "isi_spoof_%",
                              "bona_yang_masuk_sini_%", "spoof_yang_masuk_sini_%"]].to_string(index=False))
    print("tersimpan:", out)


if __name__ == "__main__":
    main()
