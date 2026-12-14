"""Verifikasi pipeline aplikasi dengan emulasi fp16 (kriteria utama revisi, docs/uji-kecocokan-app.md).

Untuk 24 file di runs/dev_audio_sample/selection.csv:
 (1) input model aplikasi (app/inference.py: load_audio + pad) identik dengan read_segment B0
 (2) model yang sama, dijalankan dengan torch.autocast("cpu", float16) (meniru AMP fp16 B0 di T4),
     cocok dengan skor dev tersimpan: kriteria a/b/c seperti uji awal
Juga melaporkan pergeseran fp32 (dipakai aplikasi) vs fp16 sebagai sifat model, bukan kriteria lulus.

Catatan: autocast fp16 di CPU lambat (~11 detik per potongan di laptop pengguna). Script ini
hanya untuk verifikasi; aplikasi tetap fp32.

Output: runs/dev_audio_sample/check_fp16_emulation.csv dan .json
Jalankan dari root project:  python scripts/check_app_fp16_emulation.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "scripts"))
import inference as inf  # noqa: E402
from check_app_vs_dev import read_segment_b0  # noqa: E402

SAMPLE = ROOT / "runs" / "dev_audio_sample"
ABS_TOL, REL_TOL = 0.05, 0.01
SENSITIVE = 0.1   # skor yang berjarak < 0,1 dari t_low/threshold dianggap sensitif terhadap presisi


def crit_a(s, ref):
    return bool(abs(s - ref) < ABS_TOL or (ref != 0 and abs(s - ref) / abs(ref) < REL_TOL))


@torch.no_grad()
def scores(X, fp16):
    x = torch.from_numpy(X).to(inf.DEVICE)
    with torch.autocast(inf.DEVICE, dtype=torch.float16, enabled=fp16):
        _, out = inf.MODEL(x, Freq_aug=False)
    return out.float()[:, 1].cpu().numpy().astype(float)


def main():
    sel = pd.read_csv(SAMPLE / "selection.csv")
    paths = [SAMPLE / "dev" / f"{n}.flac" for n in sel.FLAC_FILE_NAME]
    X = np.stack([inf.pad(inf.load_audio(p)) for p in paths]).astype(np.float32)
    same = [bool(np.array_equal(X[i], read_segment_b0(p, inf.NB_SAMP))) for i, p in enumerate(paths)]
    s32 = scores(X, fp16=False)
    s16 = np.concatenate([scores(X[i:i + 6], fp16=True) for i in range(0, len(X), 6)])
    ref = sel.skor_tersimpan.to_numpy(float)
    thr, tl = inf.THRESHOLD, inf.T_LOW

    df = pd.DataFrame({
        "file": sel.FLAC_FILE_NAME, "KEY": sel.KEY, "alasan": sel.alasan,
        "input_identik_b0": same, "skor_tersimpan_fp16_T4": ref,
        "skor_emulasi_fp16_cpu": s16, "skor_app_fp32_cpu": s32,
        "selisih_emulasi_vs_tersimpan": s16 - ref, "selisih_fp32_vs_tersimpan": s32 - ref,
    })
    df["emulasi_lulus_a"] = [crit_a(s, r) for s, r in zip(s16, ref)]
    df["emulasi_keputusan_sama"] = (s16 > thr) == (ref > thr)
    df["emulasi_tingkat_sama"] = [inf.level(a) == inf.level(b) for a, b in zip(s16, ref)]
    df["tingkat_tersimpan"] = [inf.level(r) for r in ref]
    df["tingkat_app_fp32"] = [inf.level(s) for s in s32]
    df["keputusan_tersimpan"] = np.where(ref > thr, "bona", "spoof")
    df["keputusan_app_fp32"] = np.where(s32 > thr, "bona", "spoof")
    df["jarak_ke_batas"] = np.minimum(abs(ref - tl), abs(ref - thr))
    df["sensitif_presisi"] = df.jarak_ke_batas < SENSITIVE

    d32 = np.abs(s32 - ref)
    changed = df[(df.tingkat_tersimpan != df.tingkat_app_fp32) | (df.keputusan_tersimpan != df.keputusan_app_fp32)]
    summary = {
        "kriteria_1_input_identik": f"{sum(same)}/{len(same)}",
        "kriteria_2_emulasi_fp16": {
            "selisih_abs_maks": float(np.abs(s16 - ref).max()),
            "selisih_abs_rata2": float(np.abs(s16 - ref).mean()),
            "a": f"{int(df.emulasi_lulus_a.sum())}/{len(df)}",
            "b": f"{int(df.emulasi_keputusan_sama.sum())}/{len(df)}",
            "c": f"{int(df.emulasi_tingkat_sama.sum())}/{len(df)}",
        },
        "pipeline_benar": bool(all(same) and df.emulasi_lulus_a.all() and df.emulasi_keputusan_sama.all()
                               and df.emulasi_tingkat_sama.all()),
        "pergeseran_fp32_vs_tersimpan (sifat model, bukan kriteria)": {
            "selisih_abs_maks": float(d32.max()), "selisih_abs_rata2": float(d32.mean()),
            "selisih_fp32_vs_emulasi_fp16_maks": float(np.abs(s32 - s16).max()),
            "file_berganti_keputusan_atau_tingkat": changed[["file", "skor_tersimpan_fp16_T4", "skor_app_fp32_cpu",
                                                              "tingkat_tersimpan", "tingkat_app_fp32"]].to_dict("records"),
            "file_sensitif_presisi_(<0,1_dari_batas)": df.loc[df.sensitif_presisi, "file"].tolist(),
        },
        "device": inf.DEVICE, "torch": torch.__version__,
    }
    df.to_csv(SAMPLE / "check_fp16_emulation.csv", index=False)
    json.dump(summary, open(SAMPLE / "check_fp16_emulation.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    pd.set_option("display.width", 250)
    print(df[["file", "skor_tersimpan_fp16_T4", "skor_emulasi_fp16_cpu", "skor_app_fp32_cpu",
              "emulasi_lulus_a", "emulasi_tingkat_sama", "sensitif_presisi"]].round(5).to_string(index=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not summary["pipeline_benar"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
