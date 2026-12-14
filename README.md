# Cek Suara: Asli atau Buatan AI?

Deteksi suara kloning AI (bona fide vs spoof) untuk membantu orang tua menghindari penipuan lewat voice note
WhatsApp. Final project Deep Learning COMP6826001. Model aplikasi: **B0 = AASIST baseline**, dilatih pada subset
ASVspoof 5 Track 1.

**Alat bantu peringatan, bukan penentu.** Selalu pastikan lewat cara lain, misalnya menelepon balik nomor yang
sudah dikenal.

## Struktur folder

| Folder/file | Isi |
|---|---|
| `app/` | Aplikasi Gradio (UI, inferensi, batas tingkat, kode model) |
| `notebooks/` | Notebook training B0, E1, E2 dan pembuatan subset data (tanpa output) |
| `scripts/` | Script analisis dan verifikasi |
| `download_model.py` | Mengunduh bobot B0 dari Hugging Face dan memeriksa SHA-256 |

## Instal

Teruji di Windows 11, Python 3.12, CPU.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r app/requirements.txt
```

`ffmpeg` di PATH hanya dibutuhkan untuk file `.m4a`/`.aac`.

## Unduh model dan jalankan

```
python download_model.py
python app/app.py
```

Buka http://127.0.0.1:7860 (hanya localhost). Bobot dan model card ada di
[jevonjustin/DeepLearning_CekSuara](https://huggingface.co/jevonjustin/DeepLearning_CekSuara).

## Hasil

Metrik resmi ASVspoof 5 pada subset (lebih kecil lebih baik). Karena memakai subset, angka ini **tidak bisa
dibandingkan langsung** dengan tabel resmi.

| Eksperimen | dev minDCF | dev EER (%) | eval minDCF | eval EER (%) |
|---|---:|---:|---:|---:|
| B0: AASIST baseline | 0,3305 | 17,30 | 0,5805 | 24,56 |
| E1: RawNet2 | 0,7721 | 32,48 | 0,9415 | 41,63 |
| E2: AASIST + augmentasi codec | 0,3191 | 15,64 | 0,6003 | 24,87 |

E2 sedikit lebih baik dari B0 di dev, tetapi tidak di eval, jadi aplikasi memakai B0.

Sumber: B0 dan E2 dari `metrics.json` masing-masing run; E1 disalin dari log run training
(`log_experiments_v5.txt`, baris 244 dan 258). File run tidak dipublikasikan.

| Split | Total | Bona fide | Spoof |
|---|---:|---:|---:|
| train | 37594 | 18797 | 18797 |
| dev | 10000 | 5000 | 5000 |
| eval | 20000 | 10000 | 10000 |

## Uji dunia nyata kecil (kualitatif)

| Kelompok | n | aman | ragu | curiga |
|---|---:|---:|---:|---:|
| Suara sendiri, rekaman laptop | 10 | 10 | 0 | 0 |
| Suara sendiri, voice note WhatsApp | 10 | 9 | 1 | 0 |
| TTS Indonesia (edge-tts) | 20 | 5 | 7 | 8 |

Catatan: semua suara asli berasal dari **satu pembicara**, TTS hanya **dua suara** dari satu sistem. Ini uji
kualitatif, **tanpa EER/minDCF**, dan tidak menggambarkan performa umum. Audionya tidak dipublikasikan.
"aman" di app berarti "tidak ada tanda kuat", jadi 5 dari 20 file TTS **tidak terdeteksi**.

## Keterbatasan

- Data latih dan uji berbahasa Inggris. Performa untuk bahasa Indonesia belum diukur secara kuantitatif.
- Skor bukan probabilitas; model tidak terkalibrasi (actDCF eval 0,9485).
- Di eval, 26,9% suara asli (sekitar 1 dari 4) tetap tidak lolos threshold, jadi ditandai "ragu" atau "curiga".
- Suara buatan AI bisa lolos.
- Dilatih tanpa augmentasi codec. Kompresi dan resample bisa menggeser skor. Codec MLow tidak diuji.
- Aplikasi memakai fp32 di CPU, sedangkan angka hasil dihitung dengan AMP fp16 di GPU: skor bisa bergeser sekitar
  ±0,08, sehingga keputusan untuk skor yang dekat batas bisa berbeda.
- Tingkat ditentukan dari ~4 detik pertama audio saja.

## Tentang notebook dan script

- Notebook membaca **dataset Kaggle privat** dan **Kaggle Secret** milik penulis, jadi **tidak bisa dijalankan apa
  adanya**. `notebooks/asvspoof5_download.ipynb` menunjukkan cara subset dibuat.
- Script di `scripts/` membaca folder `runs/` (output run) yang tidak dipublikasikan. Fungsinya sebagai **catatan
  verifikasi** cara angka dihitung dan cara aplikasi diperiksa.

## Atribusi

### AASIST

Lisensi MIT, Copyright (c) 2021-present NAVER Corp. Kode diambil dari repo resmi
[asvspoof-challenge/asvspoof5](https://github.com/asvspoof-challenge/asvspoof5), commit `fe23d30`
(`Baseline-AASIST`), turunan dari [clovaai/aasist](https://github.com/clovaai/aasist).

Bagian yang berasal dari AASIST:

- `app/model/AASIST.py` dan `app/model/AASIST_ASVspoof5.conf` (salinan dari repo resmi);
- `app/inference.py`: cara memuat model dan repeat-padding mengikuti baseline;
- notebook B0 dan E2: meng-clone repo resmi dan memakai model AASIST-nya. Notebook E1 memakai baseline RawNet2
  dari repo yang sama.

Teks lisensi: `app/model/LICENSE-AASIST` dan `app/model/NOTICE-AASIST`.

> Jung et al. (2022). AASIST: Audio anti-spoofing using integrated spectro-temporal graph attention networks.
> *ICASSP 2022*, 6367-6371.

### Dataset

**ASVspoof 5** (Track 1): database-nya berlisensi **Open Data Commons Attribution License (ODC-By)** dan data
bona fide-nya berlisensi **CC BY 4.0**, menurut bagian *Copyright and License* di `README.txt` resmi Zenodo, DOI [10.5281/zenodo.14498691](https://doi.org/10.5281/zenodo.14498691).

> Wang et al. (2025). ASVspoof 5: Design, Collection and Validation of Resources for Spoofing, Deepfake, and Adversarial Attack Detection Using Crowdsourced Speech.
> *Computer Speech & Language*, 95, 101825.
> [arXiv:2502.08857](https://arxiv.org/abs/2502.08857)

Bobot dilatih dari subset ASVspoof 5 yang diambil lewat mirror Hugging Face
[`jungjee/asvspoof5`](https://huggingface.co/datasets/jungjee/asvspoof5) (subset seimbang, seed 42).
**Tidak ada audio dataset yang ikut dipublikasikan.**

### Tema

Tema Gradio [`deepkyu/compact-theme`](https://huggingface.co/spaces/deepkyu/compact-theme), diunduh dari Hugging
Face Hub saat aplikasi dijalankan (tidak disertakan di repo ini).

## Lisensi

Kode di repo ini berlisensi MIT (`LICENSE`). File AASIST tetap berlisensi MIT milik NAVER Corp.
