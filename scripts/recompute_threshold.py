"""Hitung ulang threshold dev-EER dan metrik di threshold itu dari file skor sebuah run.

Generalisasi dari scripts/recompute_b0_threshold.py (logika sama; script lama tidak diubah).
Hasilnya adalah HITUNG ULANG dari file skor, bukan output run.

- Skor: kolom `score` di final/scores_{dev,eval}.csv (logit bona fide; label bona fide = 1, spoof = 0).
- compute_eer / compute_mindcf / compute_actDCF / calculate_CLLR: evaluation-package resmi commit
  fe23d30, salinan di runs/official-fe23d30/evaluation-package/calculate_modules.py.
- Aturan keputusan (sama dengan kode resmi): bona fide jika skor > threshold.
- Threshold dipilih dari dev saja; label eval tidak dipakai memilih threshold.

Sanity check: EER, minDCF, CLLR, actDCF hitung ulang harus sama dengan final/metrics.json
(toleransi 1e-6); kalau tidak, script berhenti. Untuk run yang mencetak threshold dan hasil di
threshold (E2 v2), nilai itu juga dibandingkan.

Jalankan dari root repo:
  python -I scripts/recompute_threshold.py --run b0
  python -I scripts/recompute_threshold.py --run e2v2
  python -I scripts/recompute_threshold.py --final <folder final> --out <file json> --label "<label>"
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL = ROOT / "runs" / "official-fe23d30" / "evaluation-package"
sys.path.insert(0, str(OFFICIAL))
from calculate_modules import calculate_CLLR, compute_actDCF, compute_eer, compute_mindcf  # noqa: E402

PSPOOF, CMISS, CFA = 0.05, 1, 10  # calculate_metrics.py:15-19

PRESETS = {
    "b0": (ROOT / "runs/asvspoof5-aasist-baseline_v3/runs/B0_aasist_baseline/final",
           ROOT / "runs/asvspoof5-aasist-baseline_v3/recomputed_threshold_v2.json",
           "dihitung ulang dari skor B0 v3 (bukan output run)"),
    "e2v2": (ROOT / "runs/E2_aasist_codecaug_v2/runs/E2_aasist_codecaug_v2/final",
             ROOT / "runs/E2_aasist_codecaug_v2/recomputed_threshold.json",
             "dihitung ulang dari skor E2 v2 (bukan output run)"),
}


def load(final, split):
    df = pd.read_csv(final / f"scores_{split}.csv")
    assert set(df["label"].unique()) <= {0, 1}
    assert ((df["label"] == 1) == (df["KEY"] == "bonafide")).all()  # bona fide = 1
    if "logit_bona" in df.columns:
        assert np.array_equal(df["score"].to_numpy(), df["logit_bona"].to_numpy())
    return df["score"].to_numpy(np.float64), df["label"].to_numpy(int)


def official_metrics(score, label):
    bona, spoof = score[label == 1], score[label == 0]
    eer, frr, far, thr, eer_thr = compute_eer(bona, spoof)
    mindcf, _ = compute_mindcf(frr, far, thr, PSPOOF, CMISS, CFA)
    actdcf, act_thr = compute_actDCF(bona, spoof, PSPOOF, CMISS, CFA)
    return {"EER_%": 100 * float(eer), "minDCF": float(mindcf), "CLLR": float(calculate_CLLR(bona, spoof)),
            "actDCF": float(actdcf), "eer_threshold": float(eer_thr), "actDCF_threshold": float(act_thr)}


def apply_threshold(score, label, thr):
    pred = (score > thr).astype(int)  # 1 = bona fide
    tp_b = int(((label == 1) & (pred == 1)).sum())
    fn_b = int(((label == 1) & (pred == 0)).sum())
    fp_b = int(((label == 0) & (pred == 1)).sum())
    tn_b = int(((label == 0) & (pred == 0)).sum())
    n_bona, n_spoof = tp_b + fn_b, fp_b + tn_b
    return {
        "n": int(label.size), "n_bona": n_bona, "n_spoof": n_spoof,
        "accuracy_%": 100 * (tp_b + tn_b) / label.size,
        "bona_correct_%": 100 * tp_b / n_bona,          # recall bona fide
        "spoof_detected_%": 100 * tn_b / n_spoof,       # recall spoof
        "precision_bona_%": 100 * tp_b / max(1, tp_b + fp_b),
        "precision_spoof_%": 100 * tn_b / max(1, tn_b + fn_b),
        "balanced_accuracy_%": 50 * (tp_b / n_bona + tn_b / n_spoof),
        "cm": {"bona_as_bona": tp_b, "bona_as_spoof": fn_b, "spoof_as_bona": fp_b, "spoof_as_spoof": tn_b},
        "n_skor_sama_dengan_threshold": {"bona": int(((score == thr) & (label == 1)).sum()),
                                         "spoof": int(((score == thr) & (label == 0)).sum())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=sorted(PRESETS))
    ap.add_argument("--final")
    ap.add_argument("--out")
    ap.add_argument("--label")
    a = ap.parse_args()
    if a.run:
        final, out, label = PRESETS[a.run]
    else:
        final, out, label = Path(a.final), Path(a.out), a.label
    met = json.loads((final / "metrics.json").read_text())["results"]

    data = {s: load(final, s) for s in ("dev", "eval")}
    sanity = {}
    for split, (s, y) in data.items():
        r = official_metrics(s, y)
        ok = all(abs(r[k] - met[split][k]) < 1e-6 for k in ("EER_%", "minDCF", "CLLR", "actDCF"))
        sanity[split] = {"hitung_ulang": r, "metrics_json": {k: met[split][k] for k in ("EER_%", "minDCF", "CLLR", "actDCF")},
                         "cocok": ok}
        if not ok:
            raise SystemExit(f"sanity check {split} gagal: {sanity[split]}")

    thr = sanity["dev"]["hitung_ulang"]["eer_threshold"]
    res = {s: apply_threshold(*data[s], thr) for s in ("dev", "eval")}

    # bandingkan dengan output run bila run mencetak hasil di threshold (E2 v2)
    vs_run = {}
    for split in ("dev", "eval"):
        if "at_dev_threshold" in met[split]:
            t = met[split]["at_dev_threshold"]
            vs_run[split] = {
                # CSV menyimpan skor dengan 8 digit bermakna (mis. 4.6679688), sedangkan run memakai
                # nilai fp16 persis (4.66796875); selisih < 1e-6 = beda presisi penulisan CSV
                "threshold_run": met[split]["dev_eer_threshold"],
                "selisih_threshold": abs(met[split]["dev_eer_threshold"] - thr),
                "threshold_cocok": abs(met[split]["dev_eer_threshold"] - thr) < 1e-6,
                "accuracy_run_%": 100 * t["accuracy"], "accuracy_cocok": abs(100 * t["accuracy"] - res[split]["accuracy_%"]) < 1e-9,
                "cm_cocok": t["cm"] == res[split]["cm"],
                "precision_spoof_cocok": abs(100 * t["precision_spoof"] - res[split]["precision_spoof_%"]) < 1e-9,
                "recall_spoof_cocok": abs(100 * t["recall_spoof"] - res[split]["spoof_detected_%"]) < 1e-9,
            }

    rel = lambda p: str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")  # noqa: E731
    out_d = {
        "label": label,
        "script": "scripts/recompute_threshold.py",
        "sumber_skor": {s: rel(final / f"scores_{s}.csv") for s in ("dev", "eval")},
        "kolom_skor": "score (logit bona fide)",
        "fungsi_resmi": "runs/official-fe23d30/evaluation-package/calculate_modules.py",
        "aturan_keputusan": "bona fide jika score > threshold",
        "threshold_dev_eer": thr,
        "sanity_check_vs_metrics_json": sanity,
        "dev_pada_threshold": res["dev"],
        "eval_pada_threshold": res["eval"],
        "banding_dengan_output_run": vs_run or "run ini tidak menyimpan hasil di threshold",
    }
    Path(out).write_text(json.dumps(out_d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": rel(out), "threshold": thr, "eval_acc_%": res["eval"]["accuracy_%"],
                      "dev_acc_%": res["dev"]["accuracy_%"], "vs_run": vs_run}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
