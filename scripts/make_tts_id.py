"""Bacakan 10 kalimat uji (scripts/data/kalimat.txt) dengan edge-tts, 2 suara Indonesia.

Hasil: runs/realworld_test/tts_id/<suara>_<id>.mp3 (20 file) dan metadata.csv
(file, suara, gender, id_kalimat, jenis, kalimat, tanggal, versi_edge_tts).
Semua file TTS ini berlabel spoof (suara buatan mesin) untuk uji detektor.

Kalau edge-tts gagal (mis. tanpa internet), script berhenti dengan pesan error; tidak ada
layanan cadangan (sesuai instruksi pengguna).

Jalankan dari root project:  python scripts/make_tts_id.py
"""
import asyncio
import csv
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import edge_tts

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "realworld_test"
KALIMAT = Path(__file__).resolve().parent / "data" / "kalimat.txt"
OUT = BASE / "tts_id"
VOICES = {"id-ID-ArdiNeural": "pria", "id-ID-GadisNeural": "wanita"}  # dari `edge-tts --list-voices`


def read_sentences():
    rows = []
    for line in KALIMAT.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        sid, kind, text = line.split("\t")
        rows.append((sid, kind, text))
    assert len(rows) == 10, f"harus 10 kalimat, dapat {len(rows)}"
    return rows


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    available = {v["ShortName"] for v in await edge_tts.list_voices()}
    missing = set(VOICES) - available
    if missing:
        sys.exit(f"Suara tidak tersedia di edge-tts: {sorted(missing)}")
    ver = version("edge-tts")
    meta = []
    for voice, gender in VOICES.items():
        short = voice.split("-")[2].replace("Neural", "").lower()  # ardi / gadis
        for sid, kind, text in read_sentences():
            fn = f"{short}_{sid}.mp3"
            await edge_tts.Communicate(text, voice).save(str(OUT / fn))
            if (OUT / fn).stat().st_size == 0:
                sys.exit(f"edge-tts menghasilkan file kosong: {fn}")
            meta.append({"file": fn, "suara": voice, "gender": gender, "id_kalimat": sid, "jenis": kind,
                         "kalimat": text, "tanggal": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "versi_edge_tts": ver, "label": "spoof"})
            print("ok", fn)
    with open(OUT / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    print(f"{len(meta)} file + metadata.csv -> {OUT}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except SystemExit:
        raise
    except Exception as e:
        sys.exit(f"edge-tts gagal: {type(e).__name__}: {e}")
