"""Cek Suara: Asli atau Buatan AI?  (aplikasi Gradio, dua mode)

Model: B0 = AASIST baseline (ASVspoof 5 Track 1), checkpoint epoch 13 (dipilih dari dev minDCF).
Inferensi dan batas tingkat ada di inference.py dan levels.json (dihitung dari dev saja).

Jalankan dari folder app/:   python app.py      -> http://127.0.0.1:7860
"""
import html

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
import gradio as gr  # noqa: E402

import inference as inf  # noqa: E402

# ------------------------------------------------------------------ teks dan warna
DOT = {"aman": "#86b89a", "ragu": "#d4c27a", "curiga": "#ff7c00"}
LEVEL_TEXT = {
    "aman": {
        "label": "TINGKAT 1 DARI 3 · TIDAK ADA TANDA KUAT",
        "title": "Tidak ditemukan tanda kuat suara buatan AI",
        "tips": ["Suara buatan AI tetap bisa lolos. Jika pesannya meminta uang atau data pribadi, "
                 "telepon balik ke nomor yang biasa dipakai.",
                 "Jangan beri kode OTP kepada siapa pun."],
    },
    "ragu": {
        "label": "TINGKAT 2 DARI 3 · BELUM JELAS",
        "title": "Alat ini belum yakin. Pastikan dulu sebelum percaya",
        "tips": ["Telepon balik ke nomor yang biasa dipakai orang tersebut.",
                 "Tanyakan hal yang hanya keluarga tahu.",
                 "Jangan transfer uang sebelum yakin."],
    },
    "curiga": {
        "label": "TINGKAT 3 DARI 3 · MENCURIGAKAN",
        "title": "Suara ini mirip suara buatan AI",
        "tips": ["Jangan transfer uang dan jangan beri kode OTP.",
                 "Telepon balik ke nomor yang biasa dipakai orang tersebut.",
                 "Tanyakan hal yang hanya keluarga tahu."],
    },
}
LEVEL_NAME_DETAIL = {"aman": "Tingkat 1 · tidak ada tanda kuat", "ragu": "Tingkat 2 · ragu",
                     "curiga": "Tingkat 3 · curiga"}
FAMILY_NOTE = ("Hasil bisa salah: suara asli pun kadang ditandai mencurigakan. "
               "Jika ragu, selalu pastikan langsung ke orangnya.")


def fmt(x, nd=4):
    """Format angka dengan koma desimal (gaya Indonesia)."""
    return f"{x:.{nd}f}".replace(".", ",")


# Info model. Angka EER eval 24,56% berasal dari runs/.../B0_aasist_baseline/final/metrics.json.
INFO_MODEL = f"""
<div class="info-box">
<div class="info-title">Info model</div>
<ul>
<li>AASIST (B0), epoch 13 · ASVspoof 5 Track 1</li>
<li>Threshold {fmt(inf.THRESHOLD)} (dev-EER) · EER eval 24,56%</li>
<li>Potongan 4 detik ({inf.NB_SAMP:,} sampel, 16 kHz)</li>
<li>Batas tingkat: &lt; {fmt(inf.T_LOW)} curiga · {fmt(inf.T_LOW)}–{fmt(inf.THRESHOLD)} ragu ·
&gt; {fmt(inf.THRESHOLD)} tidak ada tanda kuat (dari dev)</li>
<li>Mode keputusan: {"4 detik pertama" if inf.DECISION_MODE == "first" else "rata-rata semua potongan"}</li>
<li>Presisi: fp32 (CPU). Skor bisa berbeda ±0,08 dari angka report (fp16).</li>
</ul>
</div>
""".replace(f"{inf.NB_SAMP:,}", f"{inf.NB_SAMP:,}".replace(",", "."))


# ------------------------------------------------------------------ kartu HTML
def message_card(text, big=True):
    cls = "result-card big" if big else "result-card"
    return f'<div class="{cls}"><div class="msg">{html.escape(text)}</div></div>'


def family_card(lv):
    t = LEVEL_TEXT[lv]
    tips = "".join(f"<li>{html.escape(s)}</li>" for s in t["tips"])
    return (f'<div class="result-card big">'
            f'<div class="lvl"><span class="dot" style="background:{DOT[lv]}"></span>{html.escape(t["label"])}</div>'
            f'<div class="title">{html.escape(t["title"])}</div>'
            f'<ol class="tips">{tips}</ol></div>')


def detail_card(res):
    lv = res["level"]
    if res["score"] > res["threshold"]:
        arah = "Skor di atas threshold → condong ke bona fide (suara asli)."
    else:
        arah = "Skor di bawah atau sama dengan threshold → condong ke spoof."
    return (f'<div class="result-card">'
            f'<div class="lvl"><span class="dot" style="background:{DOT[lv]}"></span>{LEVEL_NAME_DETAIL[lv]}</div>'
            f'<table class="kv">'
            f'<tr><td>Skor keputusan (logit bona fide)</td><td class="num">{fmt(res["score"])}</td></tr>'
            f'<tr><td>Threshold (dev-EER)</td><td class="num">{fmt(res["threshold"])}</td></tr>'
            f'<tr><td>Batas curiga (t_low)</td><td class="num">{fmt(res["t_low"])}</td></tr>'
            f'</table>'
            f'<div class="note">{arah} '
            f'Skor bukan probabilitas (model tidak terkalibrasi).</div></div>')


# ------------------------------------------------------------------ grafik
BG, FG, GRID = "#000000", "#d4d4d8", "#3f3f46"


def _style(ax, fig):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=FG, labelsize=9)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)


def chunk_plot(chunks, thr):
    n = len(chunks)
    fig, ax = plt.subplots(figsize=(6.4, max(1.8, 0.42 * n + 1.0)))
    _style(ax, fig)
    labels = [f"{fmt(a, 1)}–{fmt(b, 1)} d" for a, b, _ in chunks]
    scores = [s for _, _, s in chunks]
    colors = ["#71717a" if s > thr else "#c2702e" for s in scores]
    y = np.arange(n)
    ax.barh(y, scores, color=colors, height=0.6)
    ax.axvline(thr, color="#ffffff", lw=1.2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    lo, hi = min(min(scores), 0, thr), max(max(scores), thr)
    pad = 0.08 * (hi - lo + 1e-6)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel("skor (logit bona fide); garis putih = threshold")
    ax.set_title("Skor per potongan 4 detik", fontsize=10, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


_MEL = torchaudio.transforms.MelSpectrogram(sample_rate=inf.SR, n_fft=512, hop_length=160, n_mels=64)


def mel_plot(wave):
    m = _MEL(torch.from_numpy(np.ascontiguousarray(wave)))
    db = 10 * torch.log10(m + 1e-10).numpy()
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    _style(ax, fig)
    dur = len(wave) / inf.SR
    ax.imshow(db, origin="lower", aspect="auto", cmap="magma", extent=[0, dur, 0, db.shape[0]],
              vmin=db.max() - 80, vmax=db.max())
    ax.set_xlabel("waktu (detik)")
    ax.set_ylabel("pita mel")
    ax.set_title("Spektrogram mel", fontsize=10, loc="left")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ handler
def run_family(path):
    """Mode Keluarga: hanya tingkat dan saran (tanpa angka)."""
    try:
        res = inf.analyze(path, with_chunks=False)
    except inf.AudioError as e:
        return message_card(str(e))
    except Exception:
        return message_card("Maaf, terjadi kesalahan saat memeriksa suara. Coba lagi dengan file lain.")
    return family_card(res["level"])


def run_detail(path):
    """Mode Detail: kartu hasil, grafik per potongan, spektrogram, durasi."""
    try:
        res = inf.analyze(path, with_chunks=True)
    except inf.AudioError as e:
        return message_card(str(e), big=False), None, None, ""
    except Exception:
        return (message_card("Maaf, terjadi kesalahan saat memeriksa suara. Coba lagi dengan file lain.", big=False),
                None, None, "")
    plt.close("all")
    c = chunk_plot(res["chunks"], res["threshold"])
    m = mel_plot(res["wave"])
    info = (f"Durasi audio: **{fmt(res['duration_s'], 2)} detik** · "
            f"Jumlah potongan 4 detik: **{len(res['chunks'])}** "
            f"(potongan terakhir < 1 detik dibuang)")
    return detail_card(res), c, m, info


# ------------------------------------------------------------------ tema dan CSS
CSS = """
:root, .dark, .gradio-container {
  --body-background-fill: #000000; --background-fill-primary: #000000; --background-fill-secondary: #0a0a0a;
  --block-background-fill: #000000; --block-border-color: #3f3f46; --border-color-primary: #3f3f46;
  --block-radius: 4px; --radius-lg: 4px; --radius-md: 4px; --radius-sm: 4px;
  --body-text-color: #f4f4f5; --block-label-text-color: #a1a1aa;
  --color-red: #ff7c00; --color-red-500: #ff7c00; --color-red-700: #c2702e;
  --error-background-fill: #000000; --error-border-color: #ff7c00; --error-text-color: #f4f4f5;
  --error-icon-color: #ff7c00; --error-500: #ff7c00; --error-600: #c2702e;
}
body, gradio-app, .gradio-container, .main, .wrap { background: #000000 !important; }
.gradio-container { color: #f4f4f5; max-width: 1100px !important; margin: 0 auto; }
.block, .form, .panel { border-color: #3f3f46 !important; border-radius: 4px !important; }
.record-button, .stop-button, .record, .stop, .stop-button-paused { color: #ff7c00 !important; border-color: #ff7c00 !important; }
.record-button::before, .record::before, .stop-button::before { background: #ff7c00 !important; }

#app-title h1 { font-size: 30px; margin: 8px 0 2px 0; color: #ffffff; }
#app-title p { color: #a1a1aa; margin: 0 0 8px 0; font-size: 16px; }

.btn-main { background: #000000 !important; border: 2px solid #ff7c00 !important; color: #ffffff !important;
            border-radius: 4px !important; box-shadow: none !important; }
.btn-main:hover { background: #1a1007 !important; }
.btn-clear { background: #000000 !important; border: 1px solid #52525b !important; color: #e4e4e7 !important;
             border-radius: 4px !important; box-shadow: none !important; }
.btn-clear:hover { background: #18181b !important; }

.family, .family * { font-size: 20px; }
.family .btn-main, .family .btn-clear { font-size: 22px !important; min-height: 56px; }
.detail, .detail * { font-size: 14px; }
/* Tombol kecepatan putar "1x" di gr.Audio: tingginya tetap 20px, jadi font besar dari .family * membuat
   teks turun keluar kotak. Ukuran font dikunci dan teks dipusatkan dengan flex (kedua tab). */
.gradio-container button.playback, .gradio-container button.playback * {
  font-size: 12px !important; line-height: 1 !important; }
.gradio-container button.playback { display: inline-flex !important; align-items: center; justify-content: center;
  height: 22px !important; padding: 0 6px !important; }
/* gr.HTML membungkus isi dengan .html-container (padding 10px 12px dari tema) sehingga kartu hasil dan
   info model menjorok. Padding kiri-kanan dinolkan supaya tepi kiri/kanan sejajar audio dan tombol. */
.gradio-container .html-container { padding-left: 0 !important; padding-right: 0 !important; }

.result-card { border: 1px solid #3f3f46; border-radius: 4px; padding: 16px 18px; background: #000000; color: #f4f4f5; }
.result-card .lvl { color: #a1a1aa; letter-spacing: .04em; font-size: .8em; display: flex; align-items: center; gap: 10px; }
.result-card .dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; flex: none; }
.result-card .title { font-weight: 600; margin: 8px 0 6px 0; font-size: 1.25em; color: #ffffff; }
.result-card .tips { margin: 6px 0 0 1.2em; padding: 0; }
.result-card .tips li { margin: 6px 0; }
.result-card .msg { color: #e4e4e7; }
.result-card .kv { border-collapse: collapse; margin: 10px 0 6px 0; width: 100%; }
.result-card .kv, .result-card .kv tr, .result-card .kv td { border: none !important; background: transparent !important; }
.result-card .kv td { padding: 3px 0; color: #d4d4d8; }
.result-card .kv td.num { text-align: right; font-variant-numeric: tabular-nums; color: #ffffff; }
.result-card .note { color: #a1a1aa; font-size: .9em; margin-top: 6px; }
.family-note { color: #a1a1aa !important; font-size: 16px !important; }
.family-note * { font-size: 16px !important; color: #a1a1aa !important; }
.info-box { border: 1px solid #3f3f46; border-radius: 4px; padding: 12px 14px; color: #d4d4d8; }
.info-box .info-title { color: #ffffff; font-weight: 600; margin-bottom: 4px; }
.info-box ul { margin: 0 0 0 1.1em; padding: 0; }
.info-box li { margin: 3px 0; }
"""


def load_theme():
    try:
        return gr.Theme.from_hub("deepkyu/compact-theme")
    except Exception as e:  # tanpa internet / Hub gagal -> tema dasar + latar hitam lewat CSS
        print(f"[tema] deepkyu/compact-theme gagal dimuat ({type(e).__name__}); pakai gr.themes.Base()")
        return gr.themes.Base()


# ------------------------------------------------------------------ tata letak
def build_demo():
    with gr.Blocks(title="Cek Suara: Asli atau Buatan AI?") as demo:
        gr.Markdown("# Cek Suara: Asli atau Buatan AI?\nAlat bantu peringatan, bukan penentu pasti.",
                    elem_id="app-title")
        with gr.Tabs():
            with gr.Tab("Mode Keluarga", elem_classes=["family"]):
                f_audio = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                   label="Suara yang ingin dicek")
                with gr.Row():
                    f_btn = gr.Button("Periksa Suara", scale=2, elem_classes=["btn-main"])
                    f_clr = gr.Button("Hapus", scale=1, elem_classes=["btn-clear"])
                f_out = gr.HTML()
                gr.Markdown(FAMILY_NOTE, elem_classes=["family-note"])
                f_btn.click(run_family, inputs=f_audio, outputs=f_out)
                f_clr.click(lambda: (None, ""), outputs=[f_audio, f_out])

            with gr.Tab("Mode Detail", elem_classes=["detail"]):
                with gr.Row():
                    with gr.Column(scale=1):
                        d_audio = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                           label="Suara yang ingin dicek")
                        with gr.Row():
                            d_btn = gr.Button("Periksa", scale=2, min_width=80, elem_classes=["btn-main"])
                            d_clr = gr.Button("Hapus", scale=1, min_width=60, elem_classes=["btn-clear"])
                        gr.HTML(INFO_MODEL)
                    with gr.Column(scale=1):
                        d_card = gr.HTML()
                        d_chunks = gr.Plot(label="Skor per potongan 4 detik")
                        d_mel = gr.Plot(label="Spektrogram mel")
                        d_info = gr.Markdown()
                d_btn.click(run_detail, inputs=d_audio, outputs=[d_card, d_chunks, d_mel, d_info])
                d_clr.click(lambda: (None, "", None, None, ""), outputs=[d_audio, d_card, d_chunks, d_mel, d_info])
    return demo


if __name__ == "__main__":
    demo = build_demo()
    # Gradio 6: theme dan css diberikan ke launch(), bukan gr.Blocks()
    demo.launch(server_name="127.0.0.1", share=False, theme=load_theme(), css=CSS)
