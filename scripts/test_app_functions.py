"""Langkah 6: uji fungsi aplikasi lewat Python (bukan klik manual).

- File dev (FLAC asli): bona fide dan spoof, termasuk D_0001034902 (bona fide, tersimpan 'curiga')
  dan D_0002766142 (spoof A12, skor tersimpan 13,89, tersimpan 'aman').
- File .ogg Opus HASIL KONVERSI SENDIRI dari file dev (ffmpeg libopus, 16 kHz mono, 24 kbps).
  BUKAN voice note WhatsApp asli. Juga .m4a (AAC) dan .mp3 hasil konversi untuk menguji pembaca.
- Kasus error: tanpa audio, audio < 1 detik, file rusak.

Output: runs/app_test/results.csv (+ file audio konversi di runs/app_test/audio/)
Jalankan dari root project:  python scripts/test_app_functions.py
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import app as appmod  # noqa: E402
import inference as inf  # noqa: E402

SAMPLE = ROOT / "runs" / "dev_audio_sample"
OUT = ROOT / "runs" / "app_test"
AUD = OUT / "audio"
FILES = ["D_0000701611", "D_0001945315", "D_0001034902", "D_0002766142"]
CONVERT = {  # ekstensi -> argumen ffmpeg
    "ogg": ["-c:a", "libopus", "-b:a", "24k", "-ar", "16000", "-ac", "1"],
    "m4a": ["-c:a", "aac", "-b:a", "48k", "-ar", "16000", "-ac", "1"],
    "mp3": ["-c:a", "libmp3lame", "-b:a", "32k", "-ar", "16000", "-ac", "1"],
}
CONVERT_FILES = {"ogg": ["D_0000701611", "D_0002766142"], "m4a": ["D_0000701611"], "mp3": ["D_0000701611"]}


def strip_html(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip()


def main():
    AUD.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(SAMPLE / "selection.csv").set_index("FLAC_FILE_NAME")
    ff = shutil.which("ffmpeg")
    cases = [(n, "flac (dev asli)", SAMPLE / "dev" / f"{n}.flac") for n in FILES]
    for ext, names in CONVERT_FILES.items():
        for n in names:
            dst = AUD / f"{n}_konversi.{ext}"
            subprocess.run([ff, "-y", "-v", "error", "-i", str(SAMPLE / "dev" / f"{n}.flac"), *CONVERT[ext], str(dst)],
                           check=True)
            cases.append((n, f"{ext} (konversi sendiri, {' '.join(CONVERT[ext][1:4:2])})", dst))

    rows = []
    for n, kind, p in cases:
        res = inf.analyze(p, with_chunks=True)
        fam = strip_html(appmod.run_family(str(p)))
        det_card, det_chunks, det_mel, det_info = appmod.run_detail(str(p))
        info = sf.info(str(p)) if p.suffix != ".m4a" else None
        rows.append({
            "file": n, "jenis": kind, "label": sel.loc[n, "KEY"], "attack": sel.loc[n, "ATTACK_LABEL"],
            "sr_file": info.samplerate if info else "aac/ffmpeg", "durasi_s": round(res["duration_s"], 2),
            "skor_tersimpan_fp16": sel.loc[n, "skor_tersimpan"], "tingkat_tersimpan": inf.level(sel.loc[n, "skor_tersimpan"]),
            "skor_app": round(res["score"], 4), "tingkat_app": res["level"],
            "skor_per_potongan": "; ".join(f"{a:.2f}-{b:.2f}s:{s:.3f}" for a, b, s in res["chunks"]),
            "mode_keluarga": fam,
            "mode_detail_ok": det_chunks is not None and det_mel is not None and bool(det_info),
        })

    # kasus error
    short = AUD / "pendek_0_5s.wav"
    sf.write(short, np.zeros(8000, dtype=np.float32), 16000)
    broken = AUD / "rusak.ogg"
    broken.write_bytes(b"ini bukan audio" * 10)
    for name, p in [("tanpa audio", None), ("audio 0,5 detik", str(short)), ("file rusak", str(broken))]:
        rows.append({"file": name, "jenis": "kasus error", "mode_keluarga": strip_html(appmod.run_family(p)),
                     "mode_detail_ok": strip_html(appmod.run_detail(p)[0])})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print(df[["file", "jenis", "label", "skor_tersimpan_fp16", "tingkat_tersimpan", "skor_app", "tingkat_app",
              "mode_detail_ok"]].to_string(index=False))
    print()
    for r in rows:
        print(f"- {r['file']} [{r['jenis']}] keluarga: {r['mode_keluarga']}")
        if r.get("skor_per_potongan"):
            print(f"    potongan: {r['skor_per_potongan']}")


if __name__ == "__main__":
    main()
