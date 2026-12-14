"""Hitung batas 3 tingkat (aman / ragu / curiga) untuk aplikasi dari skor DEV B0.

Hanya memakai data dev (scores_dev.csv). Data eval TIDAK dibaca di script ini.

Definisi yang dipakai (keputusan pengguna, sesi aplikasi Gradio):
- curiga : skor <  t_low            (t_low = persentil ke-5 skor dev bona fide)
- ragu   : t_low <= skor <= thr_eer (thr_eer = threshold dev-EER B0)
- aman   : skor >  thr_eer          (sama dengan aturan resmi "bona fide jika score > threshold"
                                     di recomputed_threshold_v2.json)

Revisi 2: batas aman diubah dari ">=" menjadi ">" agar konsisten dengan aturan keputusan
resmi. Ini perbaikan konsistensi, bukan penyetelan dari eval. Hash versi lama dicatat di
levels.json ("riwayat_revisi").

Definisi lama (t_high = persentil ke-95 skor dev spoof) ditolak dan disimpan di
levels.json di bawah "rejected_definition" sebagai jejak.

Persentil memakai np.percentile metode default ("linear").
Skor = logit kelas bona fide (label resmi: bona fide = 1, spoof = 0).

Jalankan dari root project:
    python scripts/compute_levels.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B0 = ROOT / "runs" / "asvspoof5-aasist-baseline_v3"
DEV_SCORES = B0 / "runs" / "B0_aasist_baseline" / "final" / "scores_dev.csv"
THR_FILE = B0 / "recomputed_threshold_v2.json"
OUT = ROOT / "app" / "levels.json"

P_LOW = 5
P_HIGH_REJECTED = 95
LEVELS = ["aman", "ragu", "curiga"]


def rel(p):
    return str(Path(p).relative_to(ROOT)).replace("\\", "/")


def level_of(score, t_low, thr_eer):
    """Definisi yang dipakai aplikasi."""
    if score < t_low:
        return "curiga"
    if score > thr_eer:
        return "aman"
    return "ragu"


def level_of_rejected(score, t_low, t_high):
    """Definisi lama yang ditolak (hanya untuk jejak)."""
    if score < t_low:
        return "curiga"
    if score > t_high:
        return "aman"
    return "ragu"


def distribution(labels, levels):
    """Sebaran per tingkat. labels: 1 = bona fide, 0 = spoof."""
    labels, levels = np.asarray(labels), np.asarray(levels)
    n_bona_all, n_spoof_all = int((labels == 1).sum()), int((labels == 0).sum())
    out = {}
    for lv in LEVELS:
        m = levels == lv
        n = int(m.sum())
        n_b, n_s = int((labels[m] == 1).sum()), int((labels[m] == 0).sum())
        out[lv] = {
            "n": n,
            "n_bona": n_b,
            "n_spoof": n_s,
            "persen_dari_semua": round(100 * n / len(labels), 2),
            "proporsi_bona_dalam_tingkat": round(n_b / n, 4) if n else None,
            "proporsi_spoof_dalam_tingkat": round(n_s / n, 4) if n else None,
            "persen_bona_yang_masuk_sini": round(100 * n_b / n_bona_all, 2),
            "persen_spoof_yang_masuk_sini": round(100 * n_s / n_spoof_all, 2),
        }
    return out


def load_dev():
    df = pd.read_csv(DEV_SCORES)
    assert set(df["label"].unique()) <= {0, 1}
    assert ((df["KEY"] == "bonafide") == (df["label"] == 1)).all(), "label tidak konsisten dengan KEY"
    return df


def main():
    df = load_dev()
    thr = float(json.load(open(THR_FILE, encoding="utf-8"))["threshold_dev_eer"])

    bona = df.loc[df.label == 1, "score"].to_numpy(float)
    spoof = df.loc[df.label == 0, "score"].to_numpy(float)
    t_low = float(np.percentile(bona, P_LOW))
    print(f"t_low  (P{P_LOW} bona fide dev) = {t_low:.6f}")
    print(f"threshold dev-EER          = {thr}")
    if t_low >= thr:
        print("BERHENTI: t_low >= threshold_eer, tidak ada zona 'ragu' yang valid.")
        sys.exit(1)

    dist = distribution(df.label, [level_of(s, t_low, thr) for s in df.score])

    # Jejak definisi lama yang ditolak
    t_high = float(np.percentile(spoof, P_HIGH_REJECTED))
    dist_rej = distribution(df.label, [level_of_rejected(s, t_low, t_high) for s in df.score])

    out = {
        "keterangan": "Batas tingkat aplikasi, dihitung HANYA dari skor dev B0 (bukan eval). Dibekukan; jangan diubah berdasarkan hasil eval.",
        "t_low": t_low,
        "t_low_definisi": f"persentil ke-{P_LOW} skor dev bona fide (np.percentile, linear)",
        "threshold_eer": thr,
        "threshold_eer_sumber": rel(THR_FILE),
        "aturan": "skor < t_low -> curiga; t_low <= skor <= threshold_eer -> ragu; skor > threshold_eer -> aman",
        "riwayat_revisi": [
            {
                "revisi": 1,
                "sha256_levels_json": "847252b53fec86273f4fd917a515d60397f6568cc3f97af3ddc7204453167b44",
                "aturan": "skor < t_low -> curiga; t_low <= skor < threshold_eer -> ragu; skor >= threshold_eer -> aman",
            },
            {
                "revisi": 2,
                "sha256_levels_json": "lihat docs/uji-kecocokan-app.md (hash file ini tidak bisa ditulis di dalam dirinya sendiri)",
                "aturan": "skor < t_low -> curiga; t_low <= skor <= threshold_eer -> ragu; skor > threshold_eer -> aman",
                "alasan": ("Batas 'aman' disamakan dengan aturan keputusan resmi di recomputed_threshold_v2.json "
                           "('bona fide jika score > threshold'). Perbaikan konsistensi, bukan penyetelan dari eval. "
                           "t_low dan threshold_eer tidak berubah; hanya 4 file dev berskor tepat 4,3671875 yang pindah."),
            },
        ],
        "sumber_skor": rel(DEV_SCORES),
        "kolom_skor": "score (logit bona fide; label bona fide = 1, spoof = 0)",
        "n_dev": int(len(df)),
        "n_dev_bona": int(len(bona)),
        "n_dev_spoof": int(len(spoof)),
        "per_tingkat_dev": dist,
        "rejected_definition": {
            "aturan": "skor < t_low -> curiga; t_low <= skor <= t_high -> ragu; skor > t_high -> aman",
            "t_low": t_low,
            "t_high": t_high,
            "t_high_definisi": f"persentil ke-{P_HIGH_REJECTED} skor dev spoof (np.percentile, linear)",
            "alasan_ditolak": (
                "Di dev, persentil ke-95 skor spoof (10,95) hampir sama dengan persentil ke-95 skor bona fide (11,02), "
                "sehingga tingkat 'aman' berisi ~50,7% bona fide / 49,3% spoof: tidak memisahkan kelas. "
                "Threshold dev-EER sudah menjadi titik keputusan utama di report, jadi dipakai sebagai batas 'aman'."
            ),
            "per_tingkat_dev": dist_rej,
        },
        "script": "scripts/compute_levels.py",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(dist, indent=2))
    print("tersimpan:", OUT)


if __name__ == "__main__":
    main()
