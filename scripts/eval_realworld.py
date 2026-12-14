"""Uji dunia nyata kecil: jalankan inferensi app (app/inference.py, fungsi analyze yang sama dengan UI)
untuk semua audio di runs/realworld_test/ secara rekursif.

Kelompok dan label sebenarnya diambil dari folder:
  tts_id/               -> kelompok tts_id,             label spoof    (atau kolom label di tts_id/metadata.csv)
  own_voice/            -> kelompok own_voice,          label bona fide
  whatsapp/own_voice/   -> kelompok whatsapp_own_voice, label bona fide
  whatsapp/tts_id/      -> kelompok whatsapp_tts_id,    label spoof
File di luar folder-folder ini dilewati (dicetak sebagai peringatan).

Output (di runs/realworld_test/):
  hasil_realworld[_<subset>].csv : file, kelompok, label, durasi_s, skor_keputusan, tingkat, skor_potongan
  ringkasan_realworld[_<subset>].csv : jumlah per tingkat per kelompok
Sengaja TIDAK menghitung EER/minDCF: datanya terlalu kecil untuk metrik itu.

Jalankan dari root project:
  python scripts/eval_realworld.py                 # semua folder
  python scripts/eval_realworld.py --only tts_id   # hanya satu kelompok
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import inference as inf  # noqa: E402  (memuat model B0 + levels.json, cek sha256 checkpoint)

BASE = ROOT / "runs" / "realworld_test"
AUDIO_EXT = {".wav", ".flac", ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".mp4"}
GROUPS = {  # path relatif folder -> (kelompok, label)
    ("tts_id",): ("tts_id", "spoof"),
    ("own_voice",): ("own_voice", "bona fide"),
    ("whatsapp", "own_voice"): ("whatsapp_own_voice", "bona fide"),
    ("whatsapp", "tts_id"): ("whatsapp_tts_id", "spoof"),
}
LEVEL_ORDER = ["aman", "ragu", "curiga"]


def group_of(path):
    parts = path.relative_to(BASE).parent.parts
    for prefix, g in GROUPS.items():
        if parts[:len(prefix)] == prefix:
            return g
    return None


def metadata_labels():
    """Label dari tts_id/metadata.csv (kalau ada) untuk cek silang dengan label folder."""
    p = BASE / "tts_id" / "metadata.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["file"]: ("bona fide" if r.get("label") == "bonafide" else r.get("label")) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(g for g, _ in GROUPS.values()), help="hanya satu kelompok")
    args = ap.parse_args()

    meta = metadata_labels()
    rows, skipped = [], []
    for p in sorted(BASE.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXT:
            continue
        g = group_of(p)
        if g is None:
            skipped.append(p)
            continue
        group, label = g
        if args.only and group != args.only:
            continue
        if group == "tts_id" and p.name in meta and meta[p.name] != label:
            sys.exit(f"label metadata ({meta[p.name]}) beda dengan label folder ({label}) untuk {p.name}")
        rel = p.relative_to(BASE).as_posix()
        try:
            res = inf.analyze(str(p), with_chunks=True)
        except inf.AudioError as e:
            rows.append({"file": rel, "kelompok": group, "label": label, "durasi_s": "", "skor_keputusan": "",
                         "tingkat": f"ERROR: {e}", "skor_potongan": ""})
            continue
        chunks = ";".join(f"{a:.2f}-{b:.2f}:{s:.4f}" for a, b, s in res["chunks"])
        rows.append({"file": rel, "kelompok": group, "label": label, "durasi_s": f"{res['duration_s']:.2f}",
                     "skor_keputusan": f"{res['score']:.4f}", "tingkat": res["level"], "skor_potongan": chunks})
        print(f"{rel:40s} {res['duration_s']:6.2f}s  skor {res['score']:8.4f}  {res['level']}")
    for p in skipped:
        print(f"[lewati] {p.relative_to(BASE).as_posix()} (di luar folder kelompok)")
    if not rows:
        sys.exit("tidak ada audio yang cocok")

    suffix = f"_{args.only}" if args.only else ""
    out = BASE / f"hasil_realworld{suffix}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summ = []
    for group in sorted({r["kelompok"] for r in rows}):
        rs = [r for r in rows if r["kelompok"] == group]
        c = Counter(r["tingkat"] for r in rs)
        n_err = sum(v for k, v in c.items() if k.startswith("ERROR"))
        summ.append({"kelompok": group, "label": rs[0]["label"], "n": len(rs),
                     **{f"tingkat_{lv}": c.get(lv, 0) for lv in LEVEL_ORDER}, "error": n_err})
    out2 = BASE / f"ringkasan_realworld{suffix}.csv"
    with open(out2, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    print(f"\nthreshold dev-EER {inf.THRESHOLD} · t_low {inf.T_LOW} · mode keputusan {inf.DECISION_MODE} · fp32 {inf.DEVICE}")
    print("Ringkasan (jumlah per tingkat; aman = tingkat 1 'tidak ada tanda kuat'):")
    for s in summ:
        print("  " + ", ".join(f"{k}={v}" for k, v in s.items()))
    print(f"-> {out}\n-> {out2}")


if __name__ == "__main__":
    main()
