"""Analisis B0 (AASIST baseline, Kaggle v3) vs E2 v2 (AASIST + augmentasi codec).

Semua angka dihitung dari file output run yang tersimpan di runs/ (bukan diketik tangan):
- B0: runs/asvspoof5-aasist-baseline_v3/runs/B0_aasist_baseline/{history.csv, final/*}
- E2: runs/E2_aasist_codecaug_v2/runs/E2_aasist_codecaug_v2/{history.csv, final/*}
Skor = kolom `score` (logit bona fide) di kedua run. Label bona fide = 1, spoof = 0.
Metrik memakai evaluation-package resmi commit fe23d30 (runs/official-fe23d30/). Untuk bootstrap
dipakai versi vektor dari compute_eer/compute_mindcf; versi itu dicek identik dengan fungsi resmi
pada semua subset sebelum dipakai (kalau beda, script berhenti).

Bagian (sesuai tugas sesi 2026-11-16):
 a. tabel metrik utama dev/eval
 b. paired bootstrap eval (dan dev), 1000 resample, seed 42, stratifikasi per kelas
 c. per codec eval + kelompok seen/sebagian/unseen/tanpa codec (EER gabungan dari skor)
 d. per serangan dev/eval + korelasi Pearson/Spearman
 e. kurva training overlay
 f. distribusi skor + file yang berubah benar<->salah
 g. bukti untuk gap dev->eval

Jalankan dari root repo:  python -I scripts/analysis_b0_vs_e2.py
Keluaran: runs/analysis_b0_vs_e2/
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs" / "official-fe23d30" / "evaluation-package"))
from calculate_modules import calculate_CLLR, compute_actDCF, compute_eer, compute_mindcf  # noqa: E402

RUNS = {
    "B0": ROOT / "runs/asvspoof5-aasist-baseline_v3/runs/B0_aasist_baseline",
    "E2": ROOT / "runs/E2_aasist_codecaug_v2/runs/E2_aasist_codecaug_v2",
}
OUT = ROOT / "runs/analysis_b0_vs_e2"
PSPOOF, CMISS, CFA = 0.05, 1, 10
N_BOOT, SEED = 1000, 42
# arXiv:2502.08857 Tabel 3 vs CODEC_AUG_LIST run E2 v2 (run_config.json); docs/inventaris-run.md bagian 4d
GROUPS = {"seen": ["C01", "C08"], "sebagian": ["C05", "C06", "C07", "C11"],
          "unseen": ["C02", "C03", "C04", "C09", "C10"], "tanpa codec": ["-"]}
COLOR = {"B0": "#2a78d6", "E2": "#eb6834"}  # slot 1-2 palet dataviz, lolos validate_palette.js
CLASS_COLOR = {"bona fide": "#2a78d6", "spoof": "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


# ---------- metrik ----------
def official(score, label):
    bona, spoof = score[label == 1], score[label == 0]
    eer, frr, far, thr, eer_thr = compute_eer(bona, spoof)
    mindcf, _ = compute_mindcf(frr, far, thr, PSPOOF, CMISS, CFA)
    act, _ = compute_actDCF(bona, spoof, PSPOOF, CMISS, CFA)
    return {"EER_%": 100 * float(eer), "minDCF": float(mindcf), "CLLR": float(calculate_CLLR(bona, spoof)),
            "actDCF": float(act), "eer_threshold": float(eer_thr)}


def fast_eer_mindcf(bona, spoof):
    """Sama persis dengan compute_det_curve + compute_eer + compute_mindcf resmi, tanpa loop Python."""
    scores = np.concatenate((bona, spoof))
    labels = np.concatenate((np.ones(bona.size), np.zeros(spoof.size)))[np.argsort(scores, kind="mergesort")]
    tar = np.cumsum(labels)
    non = spoof.size - (np.arange(1, scores.size + 1) - tar)
    frr = np.concatenate(([0.0], tar / bona.size))
    far = np.concatenate(([1.0], non / spoof.size))
    i = np.argmin(np.abs(frr - far))
    eer = (frr[i] + far[i]) / 2
    c = CMISS * frr * (1 - PSPOOF) + CFA * far * PSPOOF
    return 100 * eer, c.min() / min(CMISS * (1 - PSPOOF), CFA * PSPOOF)


def at_threshold(score, label, thr):
    pred = (score > thr).astype(int)
    tp_b = int(((label == 1) & (pred == 1)).sum()); fn_b = int(((label == 1) & (pred == 0)).sum())
    fp_b = int(((label == 0) & (pred == 1)).sum()); tn_b = int(((label == 0) & (pred == 0)).sum())
    return {"acc_%": 100 * (tp_b + tn_b) / label.size,
            "recall_bona_%": 100 * tp_b / max(1, tp_b + fn_b), "recall_spoof_%": 100 * tn_b / max(1, tn_b + fp_b),
            "precision_bona_%": 100 * tp_b / max(1, tp_b + fp_b), "precision_spoof_%": 100 * tn_b / max(1, tn_b + fn_b),
            "cm": {"bona_as_bona": tp_b, "bona_as_spoof": fn_b, "spoof_as_bona": fp_b, "spoof_as_spoof": tn_b}}


# ---------- data ----------
def load():
    S, H, M = {}, {}, {}
    for m, d in RUNS.items():
        H[m] = pd.read_csv(d / "history.csv")
        M[m] = json.loads((d / "final/metrics.json").read_text())["results"]
        for split in ("dev", "eval"):
            df = pd.read_csv(d / f"final/scores_{split}.csv", keep_default_na=False)
            assert ((df.label == 1) == (df.KEY == "bonafide")).all()
            S[(m, split)] = df
    merged = {}
    for split in ("dev", "eval"):
        b, e = S[("B0", split)], S[("E2", split)]
        assert b.FLAC_FILE_NAME.is_unique and e.FLAC_FILE_NAME.is_unique
        assert set(b.FLAC_FILE_NAME) == set(e.FLAC_FILE_NAME), f"set file {split} beda"
        j = b.merge(e, on="FLAC_FILE_NAME", suffixes=("_B0", "_E2"), validate="one_to_one")
        for col in ("SPEAKER_ID", "CODEC", "ATTACK_LABEL", "KEY", "label"):
            assert (j[f"{col}_B0"] == j[f"{col}_E2"]).all(), f"{col} beda di {split}"
            j[col] = j[f"{col}_B0"]
        merged[split] = j
    return S, H, M, merged


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S, H, M, J = load()
    summary = {"sumber": {m: str(d.relative_to(ROOT)).replace("\\", "/") for m, d in RUNS.items()},
               "script": "scripts/analysis_b0_vs_e2.py",
               "catatan": "dihitung ulang dari skor B0 v3 dan E2 v2 (bukan output run)"}
    summary["n_file"] = {s: int(len(J[s])) for s in J}

    # threshold dev-EER tiap model (dari dev sendiri)
    THR = {m: official(J["dev"][f"score_{m}"].to_numpy(float), J["dev"].label.to_numpy())["eer_threshold"]
           for m in RUNS}

    # ---------- a. metrik utama ----------
    rows = []
    for split in ("dev", "eval"):
        y = J[split].label.to_numpy()
        for m in RUNS:
            s = J[split][f"score_{m}"].to_numpy(float)
            r = official(s, y)
            for k in ("EER_%", "minDCF", "CLLR", "actDCF"):  # sanity vs metrics.json run
                assert abs(r[k] - M[m][split][k]) < 1e-6, (m, split, k, r[k], M[m][split][k])
            acc_argmax = 100 * float((J[split][f"pred_{m}"].to_numpy() == y).mean())
            assert abs(acc_argmax - 100 * M[m][split]["accuracy"]) < 1e-9
            t = at_threshold(s, y, THR[m])
            rows.append({"split": split, "model": m, "minDCF": r["minDCF"], "EER_%": r["EER_%"], "CLLR": r["CLLR"],
                         "actDCF": r["actDCF"], "acc_argmax_%": acc_argmax, "threshold_dev_EER": THR[m],
                         **{f"thr_{k}": v for k, v in t.items() if k != "cm"},
                         **{f"thr_cm_{k}": v for k, v in t["cm"].items()}})
    main_tab = pd.DataFrame(rows)
    main_tab.to_csv(OUT / "a_metrik_utama.csv", index=False)
    summary["a_metrik_utama"] = main_tab.to_dict(orient="records")

    # ---------- cek fast_eer_mindcf == resmi pada semua subset yang dipakai bootstrap ----------
    def subsets(split):
        df = J[split]
        out = {"semua": np.ones(len(df), bool)}
        if split == "eval":
            for g, codes in GROUPS.items():
                out[f"kelompok: {g}"] = df.CODEC.isin(codes).to_numpy()
            for c in sorted(df.CODEC.unique()):
                out[f"codec: {c}"] = (df.CODEC == c).to_numpy()
        return out

    n_fast_checked = 0
    for split in ("dev", "eval"):
        for name, mask in subsets(split).items():
            y = J[split].label.to_numpy()[mask]
            for m in RUNS:
                s = J[split][f"score_{m}"].to_numpy(float)[mask]
                r = official(s, y)
                fe, fm = fast_eer_mindcf(s[y == 1], s[y == 0])
                assert abs(fe - r["EER_%"]) < 1e-9 and abs(fm - r["minDCF"]) < 1e-9, (split, name, m)
                n_fast_checked += 1
    summary["cek_fungsi_cepat_vs_resmi"] = f"{n_fast_checked} subset x model identik (toleransi 1e-9)"

    # ---------- b. paired bootstrap ----------
    rng = np.random.default_rng(SEED)
    boot_rows = []
    for split in ("eval", "dev"):
        df = J[split]
        y_all = df.label.to_numpy()
        for name, mask in subsets(split).items():
            idx_b = np.flatnonzero(mask & (y_all == 1)); idx_s = np.flatnonzero(mask & (y_all == 0))
            sc = {m: df[f"score_{m}"].to_numpy(float) for m in RUNS}
            corr = {m: ((sc[m] > THR[m]).astype(int) == y_all) for m in RUNS}
            point = {m: fast_eer_mindcf(sc[m][idx_b], sc[m][idx_s]) for m in RUNS}
            acc_pt = {m: 100 * corr[m][np.concatenate((idx_b, idx_s))].mean() for m in RUNS}
            d_eer, d_dcf, d_acc = np.empty(N_BOOT), np.empty(N_BOOT), np.empty(N_BOOT)
            for i in range(N_BOOT):
                rb = rng.choice(idx_b, idx_b.size, replace=True)  # indeks sama untuk B0 dan E2 (paired)
                rs = rng.choice(idx_s, idx_s.size, replace=True)
                eb, mb = fast_eer_mindcf(sc["B0"][rb], sc["B0"][rs])
                ee, me = fast_eer_mindcf(sc["E2"][rb], sc["E2"][rs])
                d_eer[i], d_dcf[i] = ee - eb, me - mb
                ri = np.concatenate((rb, rs))
                d_acc[i] = 100 * (corr["E2"][ri].mean() - corr["B0"][ri].mean())
            for metric, d, pb, pe in (("EER_%", d_eer, point["B0"][0], point["E2"][0]),
                                      ("minDCF", d_dcf, point["B0"][1], point["E2"][1]),
                                      ("acc_thr_dev_%", d_acc, acc_pt["B0"], acc_pt["E2"])):
                lo, hi = np.percentile(d, [2.5, 97.5])
                boot_rows.append({"split": split, "subset": name, "n_bona": idx_b.size, "n_spoof": idx_s.size,
                                  "metrik": metric, "B0": pb, "E2": pe, "selisih_E2_min_B0": pe - pb,
                                  "CI95_bawah": lo, "CI95_atas": hi,
                                  "CI_memuat_0": bool(lo <= 0 <= hi),
                                  "porsi_resample_E2_lebih_baik": float((d > 0).mean() if metric.startswith("acc")
                                                                         else (d < 0).mean())})
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(OUT / "b_bootstrap.csv", index=False)
    summary["b_bootstrap"] = {"n_resample": N_BOOT, "seed": SEED,
                              "cara": "paired, stratifikasi per kelas: bona fide dan spoof diresample terpisah "
                                      "dengan indeks yang sama untuk B0 dan E2; threshold dev-EER tetap (tidak "
                                      "diresample); CI = persentil 2,5 dan 97,5 dari selisih E2 - B0",
                              "hasil": boot.to_dict(orient="records")}

    # ---------- c. per codec ----------
    ev = J["eval"]
    codec_rows = []
    for c in sorted(ev.CODEC.unique()):
        g = ev[ev.CODEC == c]
        grp = next(k for k, v in GROUPS.items() if c in v)
        row = {"CODEC": c, "kelompok": grp, "n_bona": int((g.label == 1).sum()), "n_spoof": int((g.label == 0).sum())}
        for m in RUNS:
            r = official(g[f"score_{m}"].to_numpy(float), g.label.to_numpy())
            row[f"EER_{m}_%"], row[f"minDCF_{m}"] = r["EER_%"], r["minDCF"]
            row[f"acc_thr_{m}_%"] = at_threshold(g[f"score_{m}"].to_numpy(float), g.label.to_numpy(), THR[m])["acc_%"]
        row["selisih_EER_%"] = row["EER_E2_%"] - row["EER_B0_%"]
        row["selisih_minDCF"] = row["minDCF_E2"] - row["minDCF_B0"]
        codec_rows.append(row)
    codec_tab = pd.DataFrame(codec_rows)
    for m in RUNS:  # sanity vs per_codec_eval.csv run
        pc = pd.read_csv(RUNS[m] / "final/per_codec_eval.csv", keep_default_na=False).set_index("CODEC")
        for _, r in codec_tab.iterrows():
            assert abs(pc.loc[r.CODEC, "EER_%"] - r[f"EER_{m}_%"]) < 1e-9, (m, r.CODEC)
    codec_tab.to_csv(OUT / "c_per_codec_eval.csv", index=False)
    grp_rows = []
    for gname, codes in GROUPS.items():
        g = ev[ev.CODEC.isin(codes)]
        row = {"kelompok": gname, "codec": ",".join(codes), "n_bona": int((g.label == 1).sum()),
               "n_spoof": int((g.label == 0).sum())}
        for m in RUNS:
            s, y = g[f"score_{m}"].to_numpy(float), g.label.to_numpy()
            r = official(s, y)
            row[f"EER_gabungan_{m}_%"], row[f"minDCF_{m}"] = r["EER_%"], r["minDCF"]
            row[f"rata2_EER_per_codec_{m}_%"] = float(codec_tab[codec_tab.CODEC.isin(codes)][f"EER_{m}_%"].mean())
            row[f"acc_thr_{m}_%"] = at_threshold(s, y, THR[m])["acc_%"]
            row[f"median_skor_bona_{m}"] = float(np.median(s[y == 1]))
            row[f"median_skor_spoof_{m}"] = float(np.median(s[y == 0]))
        row["selisih_EER_gabungan_%"] = row["EER_gabungan_E2_%"] - row["EER_gabungan_B0_%"]
        row["selisih_minDCF"] = row["minDCF_E2"] - row["minDCF_B0"]
        grp_rows.append(row)
    grp_tab = pd.DataFrame(grp_rows)
    grp_tab.to_csv(OUT / "c_kelompok_codec_eval.csv", index=False)
    summary["c_per_codec"] = codec_tab.to_dict(orient="records")
    summary["c_kelompok_codec"] = grp_tab.to_dict(orient="records")

    # ---------- d. per serangan ----------
    att = {}
    for split in ("dev", "eval"):
        df = J[split]
        rows = []
        for a in sorted(df[df.label == 0].ATTACK_LABEL.unique()):
            row = {"ATTACK_LABEL": a, "n_spoof": int(((df.label == 0) & (df.ATTACK_LABEL == a)).sum())}
            for m in RUNS:
                bona = df[df.label == 1][f"score_{m}"].to_numpy(float)
                sp = df[(df.label == 0) & (df.ATTACK_LABEL == a)][f"score_{m}"].to_numpy(float)
                row[f"EER_{m}_%"] = 100 * float(compute_eer(bona, sp)[0])
                row[f"spoof_terdeteksi_thr_{m}_%"] = 100 * float((sp <= THR[m]).mean())
            row["selisih_EER_%"] = row["EER_E2_%"] - row["EER_B0_%"]
            rows.append(row)
        t = pd.DataFrame(rows)
        for m in RUNS:  # sanity vs per_attack_*.csv run
            pa = pd.read_csv(RUNS[m] / f"final/per_attack_{split}.csv").set_index("ATTACK_LABEL")
            for _, r in t.iterrows():
                assert abs(pa.loc[r.ATTACK_LABEL, "EER_%"] - r[f"EER_{m}_%"]) < 1e-9, (m, split, r.ATTACK_LABEL)
        t.to_csv(OUT / f"d_per_serangan_{split}.csv", index=False)
        pr = stats.pearsonr(t["EER_B0_%"], t["EER_E2_%"]); sr = stats.spearmanr(t["EER_B0_%"], t["EER_E2_%"])
        srt = t.sort_values("selisih_EER_%")
        att[split] = {
            "n_serangan": len(t), "serangan": list(t.ATTACK_LABEL),
            "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue),
            "spearman_rho": float(sr.statistic), "spearman_p": float(sr.pvalue),
            "n_membaik_(selisih<0)": int((t["selisih_EER_%"] < 0).sum()),
            "n_memburuk_(selisih>0)": int((t["selisih_EER_%"] > 0).sum()),
            "paling_membaik": srt.head(3)[["ATTACK_LABEL", "EER_B0_%", "EER_E2_%", "selisih_EER_%"]].to_dict("records"),
            "paling_memburuk": srt.tail(3)[::-1][["ATTACK_LABEL", "EER_B0_%", "EER_E2_%", "selisih_EER_%"]].to_dict("records"),
            "median_selisih_EER_%": float(t["selisih_EER_%"].median()),
        }
    summary["d_per_serangan"] = att

    # ---------- e. kurva training ----------
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    panels = [("train_loss", "Train loss (CE)"), ("dev_loss", "Dev loss (CE)"),
              ("dev_minDCF", "Dev minDCF (lebih rendah = lebih baik)"), ("dev_EER_%", "Dev EER (%)")]
    for ax, (col, title) in zip(axes.flat, panels):
        for m in RUNS:
            h = H[m]
            ax.plot(h.epoch, h[col], color=COLOR[m], lw=2, marker="o", ms=4, label=m)
            best = h.loc[h.dev_minDCF.idxmin()]
            ax.plot(best.epoch, best[col], marker="o", ms=9, mfc="white", mec=COLOR[m], mew=2, zorder=5)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Epoch", color=MUTED); ax.set_xticks(range(1, 21, 2))
    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.suptitle("Kurva training B0 vs E2 v2 (lingkaran putih = epoch terbaik menurut dev minDCF)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "Sumber: history.csv B0 v3 dan E2 v2 | scripts/analysis_b0_vs_e2.py", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(OUT / "e_kurva_training.png", dpi=150); plt.close(fig)

    curve = {}
    for m in RUNS:
        h = H[m]
        dl, dd = h.dev_loss.diff(), h.dev_minDCF.diff()
        curve[m] = {
            "epoch_terbaik": int(h.loc[h.dev_minDCF.idxmin(), "epoch"]),
            "dev_minDCF_terbaik": float(h.dev_minDCF.min()), "dev_EER_terbaik_%": float(h.loc[h.dev_minDCF.idxmin(), "dev_EER_%"]),
            "dev_minDCF_epoch20": float(h.dev_minDCF.iloc[-1]),
            "dev_loss_min": float(h.dev_loss.min()), "epoch_dev_loss_min": int(h.loc[h.dev_loss.idxmin(), "epoch"]),
            "dev_loss_epoch1": float(h.dev_loss.iloc[0]), "dev_loss_epoch20": float(h.dev_loss.iloc[-1]),
            "train_loss_epoch1": float(h.train_loss.iloc[0]), "train_loss_epoch20": float(h.train_loss.iloc[-1]),
            "dev_loss_naik_turun_(jumlah_ganti_arah)": int((np.sign(dl.dropna()).diff().fillna(0) != 0).sum()),
            "epoch_dev_loss_naik_tapi_minDCF_turun": [int(e) for e in h.epoch[(dl > 0) & (dd < 0)]],
            "std_dev_minDCF_epoch11_20": float(h.dev_minDCF.iloc[10:].std(ddof=1)),
            "std_dev_loss_epoch11_20": float(h.dev_loss.iloc[10:].std(ddof=1)),
            "spearman_dev_loss_vs_dev_minDCF": float(stats.spearmanr(h.dev_loss, h.dev_minDCF).statistic),
            "dev_acc_argmax_max": float(h.dev_acc.max()),
            "nan_steps_total": int(h.nan_steps.sum()),
            "epoch_min_rata2": float(h.epoch_min.mean()),
            "jumlah_epoch_dev_minDCF_lebih_baik_dari_B0_epoch_sama": None,
        }
    better = (H["E2"].dev_minDCF.to_numpy() < H["B0"].dev_minDCF.to_numpy())
    curve["E2"]["jumlah_epoch_dev_minDCF_lebih_baik_dari_B0_epoch_sama"] = int(better.sum())
    curve["B0"].pop("jumlah_epoch_dev_minDCF_lebih_baik_dari_B0_epoch_sama")
    summary["e_kurva_training"] = curve

    # ---------- f. distribusi skor + flips ----------
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    lo = min(ev.score_B0.min(), ev.score_E2.min()); hi = max(ev.score_B0.max(), ev.score_E2.max())
    bins = np.linspace(np.floor(lo), np.ceil(hi), 90)
    for ax, m in zip(axes, RUNS):
        for cls, lab in (("bona fide", 1), ("spoof", 0)):
            s = ev[ev.label == lab][f"score_{m}"]
            ax.hist(s, bins=bins, color=CLASS_COLOR[cls], alpha=0.55 if lab == 0 else 0.45,
                    histtype="stepfilled", edgecolor="white", linewidth=0.5, label=f"{cls} (n={len(s)})")
            ax.hist(s, bins=bins, color=CLASS_COLOR[cls], histtype="step", linewidth=1.5)
        ax.axvline(THR[m], color=INK, lw=1.5, ls="--")
        ax.text(THR[m], ax.get_ylim()[1] * 0.95, f"  threshold dev-EER {THR[m]:.3f}", color=INK, fontsize=9, va="top")
        ax.axvline(0, color=MUTED, lw=1, ls=":")
        ax.set_title(f"{m}: skor eval (logit bona fide). Kanan threshold = diputuskan bona fide", loc="left",
                     fontsize=11, color=INK)
        ax.legend(frameon=False, loc="upper left", fontsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9); ax.set_ylabel("jumlah file", color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    axes[1].set_xlabel("skor (logit bona fide)", color=MUTED)
    fig.text(0.01, 0.005, "Sumber: final/scores_eval.csv B0 v3 dan E2 v2 | scripts/analysis_b0_vs_e2.py",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "f_distribusi_skor_eval.png", dpi=150); plt.close(fig)

    flips = {}
    for split in ("dev", "eval"):
        df = J[split].copy()
        for m in RUNS:
            df[f"benar_{m}"] = ((df[f"score_{m}"] > THR[m]).astype(int) == df.label)
        b, e = df.benar_B0, df.benar_E2
        df["grup_codec"] = df.CODEC.map({c: g for g, cs in GROUPS.items() for c in cs})
        res = {"keduanya_benar": int((b & e).sum()), "keduanya_salah": int((~b & ~e).sum()),
               "B0_benar_E2_salah": int((b & ~e).sum()), "B0_salah_E2_benar": int((~b & e).sum())}
        n01, n10 = res["B0_benar_E2_salah"], res["B0_salah_E2_benar"]
        res["mcnemar_exact_p"] = float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
        res["per_kelas"] = {}
        for cls, lab in (("bona fide", 1), ("spoof", 0)):
            d = df[df.label == lab]
            res["per_kelas"][cls] = {"B0_benar_E2_salah": int((d.benar_B0 & ~d.benar_E2).sum()),
                                     "B0_salah_E2_benar": int((~d.benar_B0 & d.benar_E2).sum()),
                                     "keduanya_salah": int((~d.benar_B0 & ~d.benar_E2).sum())}
        if split == "eval":
            res["per_kelompok_codec"] = {}
            for g in GROUPS:
                d = df[df.grup_codec == g]
                res["per_kelompok_codec"][g] = {"n": int(len(d)),
                                                "B0_benar_E2_salah": int((d.benar_B0 & ~d.benar_E2).sum()),
                                                "B0_salah_E2_benar": int((~d.benar_B0 & d.benar_E2).sum())}
            # serangan tempat spoof paling banyak berubah
            sp = df[df.label == 0]
            per_a = sp.groupby("ATTACK_LABEL").apply(
                lambda d: pd.Series({"B0_benar_E2_salah": int((d.benar_B0 & ~d.benar_E2).sum()),
                                     "B0_salah_E2_benar": int((~d.benar_B0 & d.benar_E2).sum())}), include_groups=False)
            res["spoof_per_serangan"] = per_a.astype(int).to_dict(orient="index")
            df[["FLAC_FILE_NAME", "CODEC", "ATTACK_LABEL", "KEY", "score_B0", "score_E2", "benar_B0", "benar_E2"]][
                b != e].to_csv(OUT / "f_file_berubah_eval.csv", index=False)
        res["korelasi_skor_pearson"] = float(np.corrcoef(df.score_B0, df.score_E2)[0, 1])
        flips[split] = res
    summary["f_flips_di_threshold_dev_EER_masing2"] = flips

    # ---------- g. gap dev -> eval ----------
    dv = J["dev"]
    gap = {"FAKTA": {}}
    gap["FAKTA"]["serangan_dev"] = sorted(dv[dv.label == 0].ATTACK_LABEL.unique().tolist())
    gap["FAKTA"]["serangan_eval"] = sorted(ev[ev.label == 0].ATTACK_LABEL.unique().tolist())
    gap["FAKTA"]["irisan_serangan_dev_eval"] = sorted(set(gap["FAKTA"]["serangan_dev"]) & set(gap["FAKTA"]["serangan_eval"]))
    gap["FAKTA"]["codec_dev"] = sorted(dv.CODEC.unique().tolist())
    gap["FAKTA"]["codec_eval"] = sorted(ev.CODEC.unique().tolist())
    nc = ev[ev.CODEC == "-"]; wc = ev[ev.CODEC != "-"]
    per_model = {}
    for m in RUNS:
        sd, yd = dv[f"score_{m}"].to_numpy(float), dv.label.to_numpy()
        se, ye = ev[f"score_{m}"].to_numpy(float), ev.label.to_numpy()
        r_dev, r_ev = official(sd, yd), official(se, ye)
        r_nc = official(nc[f"score_{m}"].to_numpy(float), nc.label.to_numpy())
        r_wc = official(wc[f"score_{m}"].to_numpy(float), wc.label.to_numpy())
        per_model[m] = {
            "dev_EER_%": r_dev["EER_%"], "eval_tanpa_codec_EER_%": r_nc["EER_%"], "eval_dengan_codec_EER_%": r_wc["EER_%"],
            "eval_semua_EER_%": r_ev["EER_%"],
            "dev_minDCF": r_dev["minDCF"], "eval_tanpa_codec_minDCF": r_nc["minDCF"],
            "eval_dengan_codec_minDCF": r_wc["minDCF"], "eval_minDCF": r_ev["minDCF"],
            "threshold_dev_EER": r_dev["eer_threshold"], "threshold_eval_EER_(oracle)": r_ev["eer_threshold"],
            "acc_eval_thr_dev_%": at_threshold(se, ye, THR[m])["acc_%"],
            "acc_eval_thr_oracle_eval_%": at_threshold(se, ye, r_ev["eer_threshold"])["acc_%"],
            "median_skor_bona_dev": float(np.median(sd[yd == 1])), "median_skor_bona_eval": float(np.median(se[ye == 1])),
            "median_skor_spoof_dev": float(np.median(sd[yd == 0])), "median_skor_spoof_eval": float(np.median(se[ye == 0])),
            "median_skor_bona_eval_tanpa_codec": float(np.median(nc[nc.label == 1][f"score_{m}"])),
            "median_skor_bona_eval_dengan_codec": float(np.median(wc[wc.label == 1][f"score_{m}"])),
            "actDCF_dev": r_dev["actDCF"], "actDCF_eval": r_ev["actDCF"],
            "eval_recall_bona_thr_dev_%": at_threshold(se, ye, THR[m])["recall_bona_%"],
            "eval_recall_spoof_thr_dev_%": at_threshold(se, ye, THR[m])["recall_spoof_%"],
        }
        p = per_model[m]
        p["gap_serangan_baru_(eval_tanpa_codec - dev)_EER"] = p["eval_tanpa_codec_EER_%"] - p["dev_EER_%"]
        p["gap_codec_(eval_dengan - tanpa codec)_EER"] = p["eval_dengan_codec_EER_%"] - p["eval_tanpa_codec_EER_%"]
        p["rugi_kalibrasi_threshold_acc_%"] = p["acc_eval_thr_oracle_eval_%"] - p["acc_eval_thr_dev_%"]
    gap["FAKTA"]["per_model"] = per_model
    # seberapa "untung" E2 di dev: apakah unggul dev bermakna? (bootstrap dev di bagian b)
    bd = boot[(boot.split == "dev") & (boot.subset == "semua")]
    gap["FAKTA"]["bootstrap_dev_selisih"] = bd[["metrik", "selisih_E2_min_B0", "CI95_bawah", "CI95_atas"]].to_dict("records")
    gap["FAKTA"]["E2_epoch_terbaik_vs_rata2_epoch11_20_dev_minDCF"] = {
        m: {"terbaik": float(H[m].dev_minDCF.min()), "rata2_epoch11_20": float(H[m].dev_minDCF.iloc[10:].mean())}
        for m in RUNS}
    summary["g_gap_dev_eval"] = gap

    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float) + "\n",
                                        encoding="utf-8")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(main_tab.round(4).to_string(index=False))
    print(boot[boot.subset.str.startswith(("semua", "kelompok"))].round(4).to_string(index=False))
    print(grp_tab.round(3).to_string(index=False))
    print(codec_tab[["CODEC", "kelompok", "EER_B0_%", "EER_E2_%", "selisih_EER_%", "selisih_minDCF"]].round(2).to_string(index=False))
    print(json.dumps({"d": att, "e": curve, "f": flips, "g": gap}, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
