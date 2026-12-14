"""Jenis sistem serangan A09-A32 (dari paper ASVspoof 5) digabung dengan EER per serangan B0 vs E2 v2.

Metadata serangan (diketik dari sumber, dicek 2026-11-16):
- arXiv:2502.08857 v4, Tabel 2 (Bagian 3, hlm. 11 PDF; dibaca dari versi HTML https://arxiv.org/html/2502.08857v4
  karena teks PDF tabelnya teracak) dan uraian adversarial Bagian 3.2 (hlm. 14-15 PDF).
- arXiv:2408.08739 v1, Tabel 2 (hlm. 2): nama singkat sistem (ID | Type | Algorithm).
Bila kedua paper memberi nama berbeda, keduanya dicatat.

Yang dihitung (hitung ulang dari skor, bukan output run):
- EER per serangan (spoof serangan itu vs semua bona fide split yang sama), seperti notebook.
- EER per serangan eval hanya pada kondisi tanpa codec ("-"; spoof dan bona fide tanpa codec).
- Efek filter adversarial = EER(serangan berfilter) - EER(serangan dasar), bila dasar ada di eval.
- Pergeseran median skor E2 - B0 per serangan (spoof), dibanding pergeseran median skor bona fide.

Jalankan dari root repo:  python -I scripts/analysis_attack_types.py
Keluaran: runs/analysis_b0_vs_e2/d_jenis_serangan.csv, d_jenis_serangan.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs/official-fe23d30/evaluation-package"))
from calculate_modules import compute_eer  # noqa: E402

RUNS = {"B0": ROOT / "runs/asvspoof5-aasist-baseline_v3/runs/B0_aasist_baseline/final",
        "E2": ROOT / "runs/E2_aasist_codecaug_v2/runs/E2_aasist_codecaug_v2/final"}
OUT = ROOT / "runs/analysis_b0_vs_e2"
S1 = "arXiv:2502.08857v4 Tabel 2 (hlm. 11)"
S2 = "arXiv:2408.08739v1 Tabel 2 (hlm. 2)"
ADV = "arXiv:2502.08857v4 Tabel 2 + Bag. 3.2 (hlm. 14-15)"
# ATTACK: (split, jenis, sistem menurut 2502.08857, nama di 2408.08739, serangan dasar, target filter, sumber)
META = {
    "A09": ("dev", "TTS (zero-shot)", "ToucanTTS; CF, CF+Glow+F0, GST, HiFi-GAN", "ToucanTTS", None, None, f"{S1}; {S2}"),
    "A10": ("dev", "TTS (zero-shot)", "ToucanTTS; CF+Glow, GST, HiFi-GAN v2", "A09+HifiGANv2", None, None, f"{S1}; {S2}"),
    "A11": ("dev", "TTS (zero-shot)", "Tacotron2; Attention+AR, RNN-G2E, WaveGrad", "Tacotron2", None, None, f"{S1}; {S2}"),
    "A12": ("dev", "TTS (few-shot)", "unit (phone) selection, concatenative", "In-house unit-select", None, None, f"{S1}; {S2}"),
    "A13": ("dev", "VC (zero-shot)", "StarGAN-ZSVC; CNN, GRU-RNN, WaveGlow", "StarGANv2-VC", None, None, f"{S1}; {S2}"),
    "A14": ("dev", "TTS (zero-shot)", "YourTTS; normalizing flow, RawNet3, HiFi-GAN", "YourTTS", None, None, f"{S1}; {S2}"),
    "A15": ("dev", "VC (few-shot)", "CNN-VAE + CycleGAN, WaveNet [51]", "VAE-GAN", None, None, f"{S1}; {S2}"),
    "A16": ("dev", "VC (zero-shot)", "wav2vec + F0, CAM++, HiFi-GAN", "In-house ASR-based", None, None, f"{S1}; {S2}"),
    "A17": ("eval", "TTS (zero-shot)", "ZMM-TTS; BERT+TF, VQ-VAE, ECAPA, HiFi-GAN", "ZMM-TTS", None, None, f"{S1}; {S2}"),
    "A18": ("eval", "adversarial (Malafide)", "Malafide L=1025 pada A17", "A17+Malafide", "A17", "CM (AASIST)", f"{ADV}; {S2}"),
    "A19": ("eval", "TTS (few-shot)", "MaryTTS; non-uniform unit selection", "MaryTTS", None, None, f"{S1}; {S2}"),
    "A20": ("eval", "adversarial (Malafide)", "Malafide L=1025 pada A12", "A12+Malafide", "A12", "CM (AASIST)", f"{ADV}; {S2}"),
    "A21": ("eval", "TTS (zero-shot)", "ToucanTTS; CF+Glow+F0, GST, BigVGAN", "A09+BigVGAN", None, None, f"{S1}; {S2}"),
    "A22": ("eval", "TTS (zero-shot)", "ToucanTTS; CF+Glow, GST, BigVGAN", "variant of A09", None, None, f"{S1}; {S2}"),
    "A23": ("eval", "adversarial (Malafide)", "Malafide L=1025 pada A09", "A09+Malafide", "A09", "CM (AASIST)", f"{ADV}; {S2}"),
    "A24": ("eval", "VC (zero-shot)", "RNN-CNN PPG, ECAPA, HiFi-GAN", "In-house ASR-based", None, None, f"{S1}; {S2}"),
    "A25": ("eval", "VC (zero-shot)", "DiffVC; diffusion, HiFi-GAN", "DiffVC", None, None, f"{S1}; {S2}"),
    "A26": ("eval", "VC (zero-shot)", "wav2vec + F0, CAM++, HiFi-GAN", "A16+original genuine noise", None, None, f"{S1}; {S2}"),
    "A27": ("eval", "adversarial (Malacopula)", "Malacopula L=1025, K=5 pada A26", "A26+Malacopula", "A26", "ASV (CAM++)", f"{ADV}; {S2}"),
    "A28": ("eval", "TTS (zero-shot)", "YourTTS pre-trained", "Pre-trained YourTTS", None, None, f"{S1}; {S2}"),
    "A29": ("eval", "TTS (zero-shot)", "XTTS pre-trained; GPT-2", "Pre-trained XTTS", None, None, f"{S1}; {S2}"),
    "A30": ("eval", "adversarial (Malafide + Malacopula)", "Malacopula L=257, K=3 pada A18 (= Malafide pada A17)",
            "A18+Malafide+Malacopula", "A17", "CM (AASIST) lalu ASV (CAM++)", f"{ADV}; {S2}"),
    "A31": ("eval", "adversarial (Malacopula)", "Malacopula L=513, K=3 pada A22", "A22+Malacopula", "A22", "ASV (CAM++)", f"{ADV}; {S2}"),
    "A32": ("eval", "adversarial (Malacopula)", "Malacopula L=1025, K=5 pada A25", "A25+Malacopula", "A25", "ASV (CAM++)", f"{ADV}; {S2}"),
}
# EER (%) baseline resmi B02 (AASIST, dilatih pada data train penuh) per serangan: arXiv:2502.08857v4 Tabel 5 (hlm. 23)
B02_PAPER = {"A09": 7.14, "A10": 7.15, "A11": 4.81, "A12": 78.90, "A13": 14.43, "A14": 1.18, "A15": 12.93, "A16": 19.31,
             "A17": 16.44, "A18": 50.02, "A19": 59.99, "A20": 33.70, "A21": 17.05, "A22": 17.63, "A23": 32.78, "A24": 13.35,
             "A25": 21.01, "A26": 31.35, "A27": 27.60, "A28": 32.10, "A29": 8.93, "A30": 42.85, "A31": 27.48, "A32": 19.50}


def eer(b, s):
    return 100 * float(compute_eer(np.asarray(b, float), np.asarray(s, float))[0])


def main():
    sc = {}
    for split in ("dev", "eval"):
        b0 = pd.read_csv(RUNS["B0"] / f"scores_{split}.csv", keep_default_na=False)
        e2 = pd.read_csv(RUNS["E2"] / f"scores_{split}.csv", keep_default_na=False)[["FLAC_FILE_NAME", "score"]]
        sc[split] = b0.merge(e2, on="FLAC_FILE_NAME", suffixes=("_B0", "_E2"), validate="one_to_one")
    rows = []
    for a, (split, jenis, sistem, nama2408, dasar, target, sumber) in META.items():
        df = sc[split]
        bona, sp = df[df.label == 1], df[(df.label == 0) & (df.ATTACK_LABEL == a)]
        r = {"ATTACK": a, "split": split, "jenis": jenis, "sistem_2502.08857": sistem, "nama_2408.08739": nama2408,
             "serangan_dasar": dasar or "", "target_filter": target or "", "sumber": sumber,
             "EER_B02_paper_%": B02_PAPER[a], "n_spoof": len(sp)}
        for m in ("B0", "E2"):
            r[f"EER_{m}_%"] = eer(bona[f"score_{m}"], sp[f"score_{m}"])
        r["selisih_EER_%"] = r["EER_E2_%"] - r["EER_B0_%"]
        if split == "eval":
            nb, ns = bona[bona.CODEC == "-"], sp[sp.CODEC == "-"]
            r["n_spoof_tanpa_codec"] = len(ns)
            for m in ("B0", "E2"):
                r[f"EER_tanpa_codec_{m}_%"] = eer(nb[f"score_{m}"], ns[f"score_{m}"])
            r["selisih_EER_tanpa_codec_%"] = r["EER_tanpa_codec_E2_%"] - r["EER_tanpa_codec_B0_%"]
        r["median_geser_skor_spoof_E2_min_B0"] = float(np.median(sp.score_E2 - sp.score_B0))
        r["median_geser_skor_bona_E2_min_B0"] = float(np.median(bona.score_E2 - bona.score_B0))
        r["geser_relatif_(spoof - bona)"] = r["median_geser_skor_spoof_E2_min_B0"] - r["median_geser_skor_bona_E2_min_B0"]
        rows.append(r)
    t = pd.DataFrame(rows)
    by = t.set_index("ATTACK")
    # sanity: EER per serangan harus sama dengan per_attack_*.csv run
    for m in ("B0", "E2"):
        for split in ("dev", "eval"):
            pa = pd.read_csv(RUNS[m] / f"per_attack_{split}.csv").set_index("ATTACK_LABEL")
            for a in pa.index:
                assert abs(pa.loc[a, "EER_%"] - by.loc[a, f"EER_{m}_%"]) < 1e-9, (m, a)
    # efek filter adversarial terhadap serangan dasar (hanya bila dasar ada di eval; A09/A12 ada di dev)
    eff = []
    for a, row in by[by.serangan_dasar != ""].iterrows():
        d = row.serangan_dasar
        e = {"ATTACK": a, "dasar": d, "jenis": row.jenis, "dasar_di_split": META[d][0]}
        for m in ("B0", "E2"):
            e[f"EER_dasar_{m}_%"] = by.loc[d, f"EER_{m}_%"]
            e[f"EER_berfilter_{m}_%"] = row[f"EER_{m}_%"]
            e[f"efek_filter_{m}_poin"] = row[f"EER_{m}_%"] - by.loc[d, f"EER_{m}_%"]
        e["efek_filter_B02_paper_poin"] = B02_PAPER[a] - B02_PAPER[d]
        e["catatan"] = ("dasar ada di dev (bona fide dan kondisi berbeda), perbandingan kasar"
                        if META[d][0] == "dev" else "dasar dan berfilter sama-sama di eval")
        eff.append(e)
    eff = pd.DataFrame(eff)
    grp = t[t.split == "eval"].groupby("jenis").agg(n=("ATTACK", "count"), rata2_selisih_EER=("selisih_EER_%", "mean"),
                                                   rata2_selisih_EER_tanpa_codec=("selisih_EER_tanpa_codec_%", "mean"))
    # paired bootstrap (1000 resample, seed 42, stratifikasi per kelas) selisih EER E2 - B0 untuk serangan
    # adversarial dan kelompoknya (spoof kelompok digabung vs semua bona fide eval)
    ev = sc["eval"]
    rng = np.random.default_rng(42)
    sets = {a: [a] for a in ("A18", "A20", "A23", "A27", "A30", "A31", "A32")}
    sets["kelompok Malafide (A18,A20,A23)"] = ["A18", "A20", "A23"]
    sets["kelompok Malacopula (A27,A31,A32)"] = ["A27", "A31", "A32"]
    sets["kelompok non-adversarial eval"] = [a for a, v in META.items() if v[0] == "eval" and v[4] is None]
    ib = np.flatnonzero(ev.label.to_numpy() == 1)
    boots = []
    for name, atks in sets.items():
        isp = np.flatnonzero((ev.label.to_numpy() == 0) & ev.ATTACK_LABEL.isin(atks).to_numpy())
        s = {m: ev[f"score_{m}"].to_numpy(float) for m in ("B0", "E2")}
        pt = eer(s["E2"][ib], s["E2"][isp]) - eer(s["B0"][ib], s["B0"][isp])
        d = np.empty(1000)
        for i in range(1000):
            rb, rs = rng.choice(ib, ib.size), rng.choice(isp, isp.size)
            d[i] = eer(s["E2"][rb], s["E2"][rs]) - eer(s["B0"][rb], s["B0"][rs])
        lo, hi = np.percentile(d, [2.5, 97.5])
        boots.append({"subset": name, "n_spoof": int(isp.size), "selisih_EER_E2_min_B0": pt,
                      "CI95_bawah": float(lo), "CI95_atas": float(hi), "CI_memuat_0": bool(lo <= 0 <= hi)})
    boots = pd.DataFrame(boots)
    boots.to_csv(OUT / "d_bootstrap_serangan_adversarial.csv", index=False)
    print(boots.round(2).to_string(index=False))
    t.to_csv(OUT / "d_jenis_serangan.csv", index=False)
    out = {"catatan": "metadata dari paper (lihat sumber per baris); EER hitung ulang dari skor B0 v3 dan E2 v2",
           "script": "scripts/analysis_attack_types.py",
           "efek_filter_adversarial": eff.to_dict(orient="records"),
           "rata2_selisih_per_jenis_eval": grp.reset_index().to_dict(orient="records"),
           "korelasi_EER_E2_vs_B02_paper_eval": float(np.corrcoef(t[t.split == "eval"]["EER_E2_%"],
                                                                   t[t.split == "eval"]["EER_B02_paper_%"])[0, 1])}
    (OUT / "d_jenis_serangan.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    cols = ["ATTACK", "jenis", "serangan_dasar", "EER_B02_paper_%", "EER_B0_%", "EER_E2_%", "selisih_EER_%",
            "n_spoof_tanpa_codec", "EER_tanpa_codec_B0_%", "EER_tanpa_codec_E2_%", "selisih_EER_tanpa_codec_%",
            "geser_relatif_(spoof - bona)"]
    print(t[cols].round(2).to_string(index=False))
    print(eff.round(2).to_string(index=False))
    print(grp.round(2).to_string())
    print("korelasi E2 vs B02 paper (eval):", round(out["korelasi_EER_E2_vs_B02_paper_eval"], 3))


if __name__ == "__main__":
    main()
