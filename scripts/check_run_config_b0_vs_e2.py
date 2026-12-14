"""Bandingkan run_config.json B0 v3 dan E2 v2: semua nilai protokol harus identik, kecuali
augmentasi codec (variabel eksperimen) dan flag pemantauan/infrastruktur.

Setiap kunci (diratakan, mis. MODEL_CFG.filts) dimasukkan ke satu kategori. Kunci yang tidak
masuk kategori mana pun dilaporkan sebagai "TIDAK TERKLASIFIKASI" supaya tidak lolos diam-diam.

Jalankan dari root repo:  python -I scripts/check_run_config_b0_vs_e2.py
Keluaran: runs/analysis_b0_vs_e2/run_config_diff.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B0 = ROOT / "runs/asvspoof5-aasist-baseline_v3/runs/B0_aasist_baseline/run_config.json"
E2 = ROOT / "runs/E2_aasist_codecaug_v2/runs/E2_aasist_codecaug_v2/run_config.json"
OUT = ROOT / "runs/analysis_b0_vs_e2/run_config_diff.json"

PROTOKOL = ["SEED", "USE_AMP", "AMP_ON", "LOSS_WEIGHT", "MAX_EPOCHS", "BATCH_SIZE", "EVAL_BATCH_SIZE", "LR",
            "LR_MIN", "BETAS", "WEIGHT_DECAY", "NB_SAMP", "NUM_WORKERS", "STEPS_PER_EPOCH", "PATIENCE",
            "REPO", "REPO_URL", "REPO_COMMIT", "RESUME_FROM", "N_PARAMS", "RUN_MODE", "TIME_LIMIT_H",
            "LOADER_TIMEOUT_S", "DEVICE", "BASE", "KAGGLE_USER", "KAGGLE_SECRET_NAME", "SYNC_CKPT"]
PREFIX = {
    "protokol": ["MODEL_CFG."],
    "variabel eksperimen (augmentasi codec)": ["CODEC_AUG", "CODECS."],
    "pemantauan / diagnosis (tidak memengaruhi training)": ["HEARTBEAT", "SYNC_ACTIVE", "SYNC_FAILS", "SYNC_TIMEOUT_S",
                                                            "SECRET_OK", "DIAG_ONLY", "DIAG_RES.", "LOCAL_T200.",
                                                            "PROBE_STEPS", "RUN_DATA_ANALYSIS",
                                                            "EVAL_OFFICIAL_REFERENCE", "EVAL_WEIGHTS"],
    "lokasi data (salin ke disk lokal)": ["COPY_TO_LOCAL", "LOCAL_BASE", "ROOTS", "EXPECTED_", "MISSING"],
    "lingkungan": ["ENV."],
    "identitas run": ["EXP_NAME", "RUN_DIR", "CKPT_DATASET", "ARCH", "SCORE_TYPE"],
    # CONF.* = salinan konfigurasi resmi yang disimpan B0; L = variabel sisa di B0 (nilai 12,
    # arti tidak tercatat, tidak dipakai E2)
    "catatan (bukan pengaturan)": ["HISTORY", "CONF.", "L"],
}


def flat(d, p=""):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(flat(v, p + k + "."))
        else:
            o[p + k] = v
    return o


def category(k):
    if k in PROTOKOL:
        return "protokol"
    if k == "SCHEDULER":
        return "protokol"
    for cat, prefixes in PREFIX.items():
        for pre in prefixes:
            if (pre.endswith(".") or pre.endswith("_")) and k.startswith(pre):
                return cat
            if k == pre or (k.startswith(pre) and pre in ("CODEC_AUG", "HEARTBEAT", "ROOTS")):
                return cat
    return "TIDAK TERKLASIFIKASI"


def main():
    b, e = flat(json.loads(B0.read_text())), flat(json.loads(E2.read_text()))
    rows = []
    for k in sorted(set(b) | set(e)):
        vb, ve = b.get(k, "<tidak ada>"), e.get(k, "<tidak ada>")
        rows.append({"kunci": k, "kategori": category(k), "sama": vb == ve,
                     "B0": vb if k != "HISTORY" else "(20 baris history)",
                     "E2": ve if k != "HISTORY" else "(20 baris history)"})

    proto = [r for r in rows if r["kategori"] == "protokol"]
    # SCHEDULER dicek terpisah di bawah (B0 tidak menyimpan kunci ini)
    proto_beda = [r for r in proto if not r["sama"] and r["kunci"] != "SCHEDULER"]
    # SCHEDULER tidak dicatat di B0; pembanding = salinan konfigurasi resmi yang disimpan B0
    sched = {"E2.SCHEDULER": e.get("SCHEDULER"), "B0.CONF.optim_config.scheduler": b.get("CONF.optim_config.scheduler"),
             "cocok": e.get("SCHEDULER") == b.get("CONF.optim_config.scheduler")}
    # hiperparameter AASIST: MODEL_CFG run vs konfigurasi resmi yang disimpan B0
    aasist = {k: {"B0": b.get(k), "E2": e.get(k), "CONF_resmi": b.get("CONF.model_config." + k.split(".", 1)[1])}
              for k in sorted(x for x in b if x.startswith("MODEL_CFG."))}
    aasist_ok = all(v["B0"] == v["E2"] == v["CONF_resmi"] for v in aasist.values())
    optim = {"LR": (b.get("LR"), e.get("LR"), b.get("CONF.optim_config.base_lr")),
             "LR_MIN": (b.get("LR_MIN"), e.get("LR_MIN"), b.get("CONF.optim_config.lr_min")),
             "WEIGHT_DECAY": (b.get("WEIGHT_DECAY"), e.get("WEIGHT_DECAY"), b.get("CONF.optim_config.weight_decay")),
             "BETAS": (b.get("BETAS"), e.get("BETAS"), b.get("CONF.optim_config.betas")),
             "BATCH_SIZE": (b.get("BATCH_SIZE"), e.get("BATCH_SIZE"), b.get("CONF.batch_size"))}
    optim_ok = all(x[0] == x[1] == x[2] for x in optim.values())

    summary = {
        "sumber": {"B0": str(B0.relative_to(ROOT)).replace("\\", "/"), "E2": str(E2.relative_to(ROOT)).replace("\\", "/")},
        "n_kunci_B0": len(b), "n_kunci_E2": len(e),
        "n_kunci_protokol_dicek": len(proto) + 1,
        "protokol_beda": proto_beda,
        "protokol_identik": not proto_beda and sched["cocok"] and aasist_ok and optim_ok,
        "nilai_protokol": {r["kunci"]: r["B0"] for r in proto},
        "scheduler": sched,
        "hiperparameter_AASIST_vs_konfigurasi_resmi": {"identik": aasist_ok, "detail": aasist},
        "optimizer_vs_konfigurasi_resmi_[B0,E2,resmi]": {"identik": optim_ok, "detail": optim},
        "tidak_terklasifikasi": [r["kunci"] for r in rows if r["kategori"] == "TIDAK TERKLASIFIKASI"],
        "beda_per_kategori": {},
    }
    for r in rows:
        if not r["sama"]:
            summary["beda_per_kategori"].setdefault(r["kategori"], []).append(
                {"kunci": r["kunci"], "B0": r["B0"], "E2": r["E2"]})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_kunci_protokol_dicek", "protokol_beda", "protokol_identik",
                                               "scheduler", "tidak_terklasifikasi")}, indent=1, default=str))
    print("nilai protokol:", json.dumps(summary["nilai_protokol"], default=str))
    for cat, items in summary["beda_per_kategori"].items():
        print(f"{cat}: {[i['kunci'] for i in items]}")


if __name__ == "__main__":
    main()
