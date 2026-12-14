"""Inferensi B0 (AASIST baseline, epoch 13) untuk aplikasi Cek Suara.

Meniru evaluasi B0 Version 3 (runs/B0_source_kaggle/v3/asvspoof5-aasist-baseline.ipynb):
- audio float32 dari soundfile, tanpa normalisasi tambahan
- 64.600 sampel PERTAMA; audio yang lebih pendek di-repeat-pad: np.tile(x, n // len(x) + 1)[:n]
- model(x, Freq_aug=False), skor = logit kelas bona fide (out[:, 1]); bona fide = 1, spoof = 0
Perbedaan yang disengaja: tanpa AMP (fp32), sedangkan evaluasi B0 asli memakai AMP fp16 di T4.

Label tingkat:
- curiga : skor <  t_low
- ragu   : t_low <= skor <= threshold_eer
- aman   : skor >  threshold_eer   (di UI: "tidak ada tanda kuat")
Batas dibaca dari app/levels.json (dihitung hanya dari dev).
"""
import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
CKPT = MODEL_DIR / "b0_epoch13_best.pth"
CKPT_SHA256 = "4ea52cc6df78d37dd8da99e4db33524c1f8af50c56fb894294340c2b19c53766"
CONF = MODEL_DIR / "AASIST_ASVspoof5.conf"
LEVELS_JSON = APP_DIR / "levels.json"
# Sumber asli threshold (kalau project lengkap tersedia) untuk cek silang
THR_SOURCE = APP_DIR.parent / "runs" / "asvspoof5-aasist-baseline_v3" / "recomputed_threshold_v2.json"

SR = 16000
NB_SAMP = 64600            # ~4,04 detik, sama dengan B0
MIN_SAMPLES = SR           # audio < 1 detik ditolak; potongan terakhir < 1 detik dibuang
DECISION_MODE = "first"    # "first" (4 detik pertama, default) atau "mean" (rata-rata semua potongan)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class AudioError(Exception):
    """Error dengan pesan ramah dalam Bahasa Indonesia."""


# ---------------------------------------------------------------- konfigurasi
def _load_levels():
    lv = json.load(open(LEVELS_JSON, encoding="utf-8"))
    if THR_SOURCE.exists():
        src = json.load(open(THR_SOURCE, encoding="utf-8"))["threshold_dev_eer"]
        assert float(src) == float(lv["threshold_eer"]), "threshold di levels.json beda dengan sumbernya"
    assert lv["t_low"] < lv["threshold_eer"]
    return lv


LEVELS = _load_levels()
T_LOW = float(LEVELS["t_low"])
THRESHOLD = float(LEVELS["threshold_eer"])


def level(score):
    """'aman' / 'ragu' / 'curiga' berdasarkan levels.json."""
    if score < T_LOW:
        return "curiga"
    if score > THRESHOLD:
        return "aman"
    return "ragu"


# ---------------------------------------------------------------- model
def _load_model():
    h = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    if h != CKPT_SHA256:
        raise RuntimeError(f"checkpoint B0 tidak cocok (sha256 {h[:12]}...)")
    spec = importlib.util.spec_from_file_location("aasist_official", MODEL_DIR / "AASIST.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = json.load(open(CONF, encoding="utf-8"))["model_config"]
    m = mod.Model(cfg)
    m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    return m.to(DEVICE).eval()


MODEL = _load_model()


@torch.no_grad()
def _forward(batch):
    """batch: np.ndarray (B, NB_SAMP) float32 -> logit bona fide (B,) dalam fp32, tanpa AMP."""
    x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(DEVICE)
    _, out = MODEL(x, Freq_aug=False)
    return out.float()[:, 1].cpu().numpy().astype(float)


# ---------------------------------------------------------------- audio
def _ffmpeg_decode(path):
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise AudioError("File ini butuh ffmpeg untuk dibaca, tetapi ffmpeg tidak ditemukan di komputer.")
    r = subprocess.run([exe, "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le",
                        "-ac", "1", "-ar", str(SR), "-"], capture_output=True, timeout=120)
    if r.returncode != 0 or not r.stdout:
        raise AudioError("File audio tidak bisa dibaca. Coba kirim ulang file suaranya.")
    return np.frombuffer(r.stdout, dtype=np.float32).copy(), SR


def load_audio(path):
    """Baca audio -> (np.float32 mono 16 kHz). wav/flac/ogg/opus/mp3 lewat soundfile, m4a (dan
    format lain yang gagal dibaca soundfile) lewat ffmpeg. Mono = rata-rata antarkanal."""
    if path is None:
        raise AudioError("Belum ada suara. Unggah file voice note atau rekam dulu.")
    path = Path(path)
    if not path.exists():
        raise AudioError("File audio tidak ditemukan. Coba unggah ulang.")
    try:
        if path.suffix.lower() in (".m4a", ".aac", ".mp4"):
            raise RuntimeError("pakai ffmpeg")
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except AudioError:
        raise
    except Exception:
        x, sr = _ffmpeg_decode(path)
    if sr != SR:
        x = AF.resample(torch.from_numpy(np.ascontiguousarray(x)), sr, SR).numpy()
    x = np.asarray(x, dtype=np.float32)
    if len(x) < MIN_SAMPLES:
        raise AudioError("Suaranya terlalu pendek (kurang dari 1 detik). Rekam atau kirim suara yang lebih panjang.")
    if not np.isfinite(x).all():
        raise AudioError("File audio rusak (berisi nilai tidak valid).")
    return x


def pad(x, n=NB_SAMP):
    """SAMA dengan read_segment B0 (random_crop=False): n sampel pertama, atau repeat-padding."""
    if len(x) >= n:
        return x[:n]
    return np.tile(x, n // len(x) + 1)[:n]


# ---------------------------------------------------------------- skor
def score_first(wave):
    """Skor 64.600 sampel pertama (dipakai untuk KEPUTUSAN, sama dengan evaluasi B0)."""
    return float(_forward(pad(wave)[None])[0])


def score_chunks(wave):
    """Potongan 64.600 sampel tanpa overlap. Potongan terakhir < 1 detik dibuang, sisanya di-pad
    dengan fungsi yang sama. Hasil: list (mulai_detik, selesai_detik, skor). Info tambahan saja."""
    segs, bounds = [], []
    for start in range(0, len(wave), NB_SAMP):
        seg = wave[start:start + NB_SAMP]
        if len(seg) < MIN_SAMPLES:
            break
        segs.append(pad(seg))
        bounds.append((start / SR, (start + len(seg)) / SR))
    if not segs:
        return []
    scores = []
    for i in range(0, len(segs), 16):
        scores.extend(_forward(np.stack(segs[i:i + 16])))
    return [(a, b, float(s)) for (a, b), s in zip(bounds, scores)]


def decision_score(wave, chunks=None):
    if DECISION_MODE == "first":
        return score_first(wave)
    if DECISION_MODE == "mean":
        chunks = chunks if chunks is not None else score_chunks(wave)
        return float(np.mean([s for _, _, s in chunks]))
    raise ValueError(f"DECISION_MODE tidak dikenal: {DECISION_MODE}")


def analyze(path, with_chunks=True):
    """Satu pintu untuk UI: baca audio, hitung skor keputusan, tingkat, dan (opsional) potongan."""
    wave = load_audio(path)
    chunks = score_chunks(wave) if with_chunks else None
    s = decision_score(wave, chunks)
    return {"wave": wave, "duration_s": len(wave) / SR, "score": s, "level": level(s),
            "chunks": chunks, "threshold": THRESHOLD, "t_low": T_LOW, "decision_mode": DECISION_MODE}
