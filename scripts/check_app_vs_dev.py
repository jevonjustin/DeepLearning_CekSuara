"""Langkah 4: uji kecocokan skor aplikasi (app/inference.py, fp32 CPU) vs skor dev B0 tersimpan
(AMP fp16, Tesla T4) untuk 24 file di runs/dev_audio_sample/selection.csv.

Kriteria lulus (disepakati pengguna):
 a) |selisih| < 0,05 ATAU selisih relatif < 1% untuk SEMUA file  (gagal -> BERHENTI)
 b) keputusan di threshold (skor > thr = condong bona fide) sama
 c) tingkat (aman/ragu/curiga) sama
 (b)/(c) boleh beda pada file yang skornya sangat dekat batas; dilaporkan, tidak dianggap gagal.

Juga dicek: pembacaan audio app == read_segment B0 (sampel identik), dan repeat-padding.

Output: runs/dev_audio_sample/check_app_vs_dev.csv dan .json
Jalankan dari root project:  python scripts/check_app_vs_dev.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import inference as inf  # noqa: E402

SAMPLE = ROOT / "runs" / "dev_audio_sample"
ABS_TOL, REL_TOL = 0.05, 0.01


def read_segment_b0(path, n):
    """Salinan read_segment dari notebook B0 Version 3 (cell 6), random_crop=False."""
    with sf.SoundFile(path) as f:
        total = f.frames
        if total >= n:
            f.seek(0)
            return f.read(n, dtype="float32")
        x = f.read(dtype="float32")
    return np.tile(x, n // len(x) + 1)[:n]


def main():
    sel = pd.read_csv(SAMPLE / "selection.csv")
    rows = []
    for r in sel.itertuples():
        p = SAMPLE / "dev" / f"{r.FLAC_FILE_NAME}.flac"
        wave = inf.load_audio(p)
        same_input = bool(np.array_equal(inf.pad(wave), read_segment_b0(p, inf.NB_SAMP)))
        s_app = inf.score_first(wave)
        s_ref = float(r.skor_tersimpan)
        d = s_app - s_ref
        rel = abs(d) / abs(s_ref) if s_ref != 0 else float("inf")
        near = min(abs(s_ref - inf.T_LOW), abs(s_ref - inf.THRESHOLD))
        rows.append({
            "file": r.FLAC_FILE_NAME, "KEY": r.KEY, "attack": r.ATTACK_LABEL, "alasan": r.alasan,
            "durasi_s": round(len(wave) / inf.SR, 2), "input_identik_b0": same_input,
            "skor_tersimpan_fp16": s_ref, "skor_app_fp32": s_app,
            "selisih": d, "selisih_abs": abs(d), "selisih_rel_%": 100 * rel,
            "lulus_a": bool(abs(d) < ABS_TOL or rel < REL_TOL),
            "keputusan_tersimpan": "bona" if s_ref > inf.THRESHOLD else "spoof",
            "keputusan_app": "bona" if s_app > inf.THRESHOLD else "spoof",
            "tingkat_tersimpan": inf.level(s_ref), "tingkat_app": inf.level(s_app),
            "jarak_ke_batas_terdekat": near,
        })
    df = pd.DataFrame(rows)
    df["sama_b"] = df.keputusan_tersimpan == df.keputusan_app
    df["sama_c"] = df.tingkat_tersimpan == df.tingkat_app

    # Cek repeat-padding (tidak ada file dev pendek di sampel): 1,5 detik sintetis
    x = np.random.default_rng(42).standard_normal(24000).astype(np.float32)
    pad_ok = bool(np.array_equal(inf.pad(x), np.tile(x, inf.NB_SAMP // len(x) + 1)[:inf.NB_SAMP]))

    summary = {
        "n_file": int(len(df)),
        "selisih_abs_maks": float(df.selisih_abs.max()),
        "selisih_abs_rata2": float(df.selisih_abs.mean()),
        "selisih_rel_maks_%": float(df["selisih_rel_%"].max()),
        "selisih_rel_rata2_%": float(df["selisih_rel_%"].mean()),
        "selisih_bertanda_rata2": float(df.selisih.mean()),
        "lulus_a_semua": bool(df.lulus_a.all()),
        "keputusan_sama": int(df.sama_b.sum()),
        "tingkat_sama": int(df.sama_c.sum()),
        "input_identik_b0_semua": bool(df.input_identik_b0.all()),
        "repeat_padding_identik": pad_ok,
        "threshold": inf.THRESHOLD, "t_low": inf.T_LOW,
        "device": inf.DEVICE, "presisi_app": "fp32 tanpa AMP",
        "presisi_tersimpan": "AMP fp16, Tesla T4 (notebook B0 Version 3)",
    }
    df.to_csv(SAMPLE / "check_app_vs_dev.csv", index=False)
    json.dump(summary, open(SAMPLE / "check_app_vs_dev.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    pd.set_option("display.width", 250)
    print(df[["file", "KEY", "skor_tersimpan_fp16", "skor_app_fp32", "selisih", "selisih_rel_%", "lulus_a",
              "tingkat_tersimpan", "tingkat_app", "input_identik_b0"]].to_string(index=False))
    print(json.dumps(summary, indent=2))
    if not summary["lulus_a_semua"]:
        print("KRITERIA (a) GAGAL -> BERHENTI")
        sys.exit(1)


if __name__ == "__main__":
    main()
