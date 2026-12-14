"""Titik operasi minDCF (threshold, miss bona fide, false accept spoof) B0 vs E2 di dev dan eval,
plus porsi spoof eval yang skornya di atas persentil 90/95 skor bona fide (ekor atas spoof).
Jalankan dari root repo:  python -I scripts/analysis_mindcf_operating_point.py
Keluaran: runs/analysis_b0_vs_e2/g_titik_operasi_minDCF.json (dihitung ulang dari skor, bukan output run)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs/official-fe23d30/evaluation-package"))
from calculate_modules import compute_eer, compute_mindcf  # noqa: E402

RUNS = {"B0": ROOT / "runs/asvspoof5-aasist-baseline_v3/runs/B0_aasist_baseline/final",
        "E2": ROOT / "runs/E2_aasist_codecaug_v2/runs/E2_aasist_codecaug_v2/final"}
out = {}
for m, d in RUNS.items():
    for split in ("dev", "eval"):
        df = pd.read_csv(d / f"scores_{split}.csv", keep_default_na=False)
        for sub, g in ({"semua": df, "tanpa codec": df[df.CODEC == "-"], "dengan codec": df[df.CODEC != "-"]}.items()
                       if split == "eval" else {"semua": df}.items()):
            b, s = g[g.label == 1].score.to_numpy(float), g[g.label == 0].score.to_numpy(float)
            _, frr, far, thr, _ = compute_eer(b, s)
            mindcf, t = compute_mindcf(frr, far, thr, 0.05, 1, 10)
            r = {"minDCF": float(mindcf), "threshold_minDCF": float(t),
                 "miss_bona_%": 100 * float((b <= t).mean()), "fa_spoof_%": 100 * float((s > t).mean())}
            for q in (90, 95):
                r[f"spoof_di_atas_p{q}_bona_%"] = 100 * float((s > np.percentile(b, q)).mean())
            out[f"{m} {split} {sub}"] = r
p = ROOT / "runs/analysis_b0_vs_e2/g_titik_operasi_minDCF.json"
p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(pd.DataFrame(out).T.round(3).to_string())
