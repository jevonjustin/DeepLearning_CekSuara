# Cek Suara: Asli atau Buatan AI?

Aplikasi Gradio untuk mencoba model B0 (AASIST baseline, ASVspoof 5 Track 1, checkpoint epoch 13)
di laptop. **Alat bantu peringatan, bukan penentu pasti.**

## Menjalankan

Dari root repo:

```
python -m pip install -r app/requirements.txt
python download_model.py
python app/app.py
```

Buka http://127.0.0.1:7860 (hanya localhost, `share=False`). Tema `deepkyu/compact-theme` diunduh dari
Hugging Face Hub saat start; kalau gagal (tanpa internet), app memakai `gr.themes.Base()` dengan latar hitam.

## Isi folder

| File | Isi |
|---|---|
| `app.py` | UI dua tab: Mode Keluarga (tingkat + saran, tanpa angka) dan Mode Detail (skor, grafik per potongan, spektrogram) |
| `inference.py` | Baca audio, padding sama dengan evaluasi B0, skor, tingkat |
| `levels.json` | Batas tingkat, dihitung **hanya dari dev** oleh `scripts/compute_levels.py` |
| `model/` | `AASIST.py` dan `AASIST_ASVspoof5.conf` dari repo resmi (commit `fe23d30`, lisensi `LICENSE-AASIST`). Checkpoint B0 epoch 13 diunduh oleh `download_model.py` (sha256 `4ea52cc6...`, dicek saat dimuat) |

## Cara kerja singkat

- Audio: `.wav/.flac/.ogg/.opus/.mp3` dibaca dengan soundfile, `.m4a` lewat ffmpeg. Diubah ke mono
  (rata-rata kanal) dan 16 kHz (`torchaudio.functional.resample`).
- Keputusan: skor (logit bona fide) dari 64.600 sampel pertama (~4 detik), repeat-padding kalau lebih pendek,
  sama dengan evaluasi B0. Audio < 1 detik ditolak.
- Tingkat: skor < 3,1718 → curiga; 3,1718–4,3672 → ragu; > 4,3672 → tidak ada tanda kuat.
  4,3672 = threshold dev-EER B0. 3,1718 = persentil ke-5 skor bona fide dev.
- Mode Detail juga menampilkan skor per potongan 4 detik (tanpa overlap; sisa < 1 detik dibuang). Ini info saja,
  bukan dasar keputusan.
- Presisi fp32 di CPU. Angka report dihitung dengan AMP fp16 di GPU, jadi skor bisa berbeda sekitar ±0,08.

## Keterbatasan

- Data latih dan uji berbahasa Inggris. Performa untuk bahasa Indonesia belum diukur secara kuantitatif.
- Skor bukan probabilitas; model tidak terkalibrasi (actDCF eval 0,9485).
- Di eval, 26,9% suara asli (sekitar 1 dari 4) tetap tidak lolos threshold, jadi ditandai "ragu" atau "curiga".
- Suara buatan AI bisa lolos.
- Dilatih tanpa augmentasi codec. Kompresi dan resample bisa menggeser skor. Codec MLow tidak diuji.
- Aplikasi memakai fp32 di CPU, sedangkan angka hasil dihitung dengan AMP fp16 di GPU: skor bisa bergeser sekitar
  ±0,08, sehingga keputusan untuk skor yang dekat batas bisa berbeda.
- Tingkat ditentukan dari ~4 detik pertama audio saja.

Uji dunia nyata kecil (termasuk voice note WhatsApp) diringkas di `README.md` pada root repo.
