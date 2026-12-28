"""
GigiLens: situs web pemeriksa awal penyakit gigi dan mulut dari foto intraoral (Streamlit).
Jalankan:  streamlit run app.py
Model dibaca dari  ./models  atau  ../oral_output/models  (file *_best.pt dari notebook), atau env MODEL_DIR.
Alat edukasi, bukan pengganti pemeriksaan dokter gigi.
"""
from __future__ import annotations

import base64, html, io, json, os, time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models
from PIL import Image, ImageOps, UnidentifiedImageError
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="GigiLens: Pemeriksa Awal Gigi dan Mulut", page_icon="🦷", layout="wide",
                   initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ konfigurasi
HERE = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = st.session_state
import inspect
FULL = {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}
CONF_MIN = 0.60                     # di bawah ini hasil ditandai "belum yakin"
MAX_MB = 10
OWNER = "Mukhamad Sofyan"
NIM = "202310370311135"
INSTITUTION = "Universitas Muhammadiyah Malang"
DATASET_URL = "https://www.kaggle.com/datasets/salmansajid05/oral-diseases"


def find_model_dir() -> Path | None:
    for p in [os.environ.get("MODEL_DIR", ""), HERE / "models", HERE.parent / "oral_output" / "models"]:
        if p and Path(p).is_dir() and list(Path(p).glob("*_best.pt")):
            return Path(p)
    return None


MODEL_DIR = find_model_dir()
TABLE_DIR = (MODEL_DIR.parent / "tables") if MODEL_DIR else None

# ------------------------------------------------------------------ pengetahuan klinis ringkas (edukasi umum)
KB = {
    "calculus": dict(name="Karang gigi", color="#C8923A", tag="Kalkulus",
        what="Plak yang mengeras karena mineral air liur, menempel di gigi dan garis gusi. Tampak sebagai kerak kuning atau cokelat.",
        signs=["Kerak keras kuning/cokelat dekat gusi", "Napas tidak sedap", "Gusi mudah merah dan berdarah"],
        causes=["Plak tidak dibersihkan tuntas", "Jarang membersihkan sela gigi", "Merokok", "Air liur kaya mineral"],
        care=["Sikat 2x sehari dengan pasta berfluoride", "Benang gigi setiap hari", "Karang gigi tidak bisa dilepas di rumah"],
        doctor="Perlu scaling (pembersihan karang gigi) oleh dokter gigi, idealnya tiap 6 bulan."),
    "caries": dict(name="Gigi berlubang (karies)", color="#E4572E", tag="Karies",
        what="Kerusakan gigi akibat asam dari bakteri plak yang melarutkan email. Awalnya bercak putih, lalu cokelat/hitam dan berlubang.",
        signs=["Bercak putih, cokelat, atau hitam", "Nyeri atau ngilu saat manis, dingin, panas", "Lubang yang terlihat"],
        causes=["Sering makan/minum manis", "Kurang fluoride", "Sikat gigi tidak teratur", "Mulut kering"],
        care=["Kurangi gula dan camilan antar waktu makan", "Sikat gigi pasta berfluoride", "Jangan menunda tambal"],
        doctor="Karies awal bisa dihentikan dengan fluoride. Yang sudah berlubang perlu ditambal. Jika nyeri berdenyut, segera periksa."),
    "gingivitis": dict(name="Radang gusi (gingivitis)", color="#D6336C", tag="Gingivitis",
        what="Peradangan gusi akibat plak di garis gusi. Masih bisa pulih total bila ditangani sejak dini.",
        signs=["Gusi merah dan bengkak", "Berdarah saat menyikat gigi", "Napas tidak sedap"],
        causes=["Plak menumpuk", "Karang gigi", "Perubahan hormon", "Merokok"],
        care=["Sikat lembut ke arah garis gusi", "Benang gigi setiap hari", "Berkumur antiseptik sesuai anjuran"],
        doctor="Periksa bila gusi berdarah lebih dari 1-2 minggu. Dibiarkan, bisa berlanjut menjadi periodontitis."),
    "hypodontia": dict(name="Hipodonsia (gigi kurang)", color="#5B7DB1", tag="Hipodonsia",
        what="Kondisi bawaan: satu atau lebih gigi permanen tidak tumbuh. Yang paling sering adalah gigi geraham kecil dan insisif lateral.",
        signs=["Ada celah karena gigi tidak tumbuh", "Gigi susu bertahan melewati usia normal", "Gigi tetangga miring atau renggang"],
        causes=["Faktor genetik", "Sindrom tertentu", "Gangguan perkembangan benih gigi"],
        care=["Rontgen panoramik memastikan ada tidaknya benih gigi", "Jaga kebersihan gigi yang ada"],
        doctor="Konsultasi ke dokter gigi atau ortodontis untuk rencana rawatan (behel, implan, atau gigi tiruan)."),
    "mouth_ulcer": dict(name="Sariawan (ulkus mulut)", color="#8E5BD1", tag="Sariawan",
        what="Luka dangkal berwarna putih/kuning berbingkai merah di jaringan lunak mulut. Umumnya sembuh sendiri.",
        signs=["Luka bulat atau lonjong yang perih", "Sakit saat makan pedas/asam", "Tepi kemerahan"],
        causes=["Gigitan atau gesekan", "Stres", "Kekurangan zat besi, B12, atau folat", "Makanan tertentu"],
        care=["Hindari makanan pedas dan asam", "Berkumur air garam hangat", "Jaga kebersihan mulut"],
        doctor="Periksa bila tidak sembuh dalam 2 minggu, sangat sering kambuh, atau ukurannya besar."),
    "tooth_discoloration": dict(name="Perubahan warna gigi", color="#2F9E8F", tag="Diskolorasi",
        what="Gigi tampak kuning, cokelat, abu-abu, atau bernoda. Bisa dari permukaan (noda) atau dari dalam gigi.",
        signs=["Gigi kuning atau kecokelatan", "Noda garis atau bercak", "Satu gigi menggelap sendiri"],
        causes=["Kopi, teh, rokok", "Fluorosis", "Obat tertentu", "Gigi mati atau trauma"],
        care=["Kurangi kopi, teh, dan rokok", "Sikat gigi teratur", "Hindari pemutih sembarangan"],
        doctor="Satu gigi yang menggelap tiba-tiba perlu diperiksa. Noda permukaan bisa dibersihkan, pemutihan oleh dokter gigi."),
}
GENERIC = dict(name="", color="#13A8B8", tag="", what="", signs=[], causes=[], care=[], doctor="Konsultasikan ke dokter gigi.")


def key_of(label: str) -> str:
    return label.strip().lower().replace(" ", "_").replace("-", "_")


def kb(label: str) -> dict:
    d = dict(GENERIC); d.update(KB.get(key_of(label), {}))
    d["name"] = d["name"] or label.replace("_", " ").title()
    return d


# ------------------------------------------------------------------ model
class Net(nn.Module):                       # harus identik dengan kelas di notebook
    def __init__(self, arch, n_classes, dropout=0.3):
        super().__init__()
        base = models.mobilenet_v2(weights=None) if arch == "MobileNetV2" else models.efficientnet_b0(weights=None)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1); self.drop = nn.Dropout(dropout); self.fc = nn.Linear(1280, n_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward_features(self, x): return self.features((x.float() - self.mean) / self.std)
    def classify(self, f): return self.fc(self.drop(self.pool(f).flatten(1)))
    def forward(self, x): return self.classify(self.forward_features(x))


@st.cache_resource(show_spinner=False)
def load_model(arch: str):
    ck = torch.load(MODEL_DIR / f"{arch}_best.pt", map_location=DEVICE)
    m = Net(ck["arch"], len(ck["class_names"]), ck["dropout"]).to(DEVICE)
    m.load_state_dict(ck["state_dict"])
    return m.eval(), list(ck["class_names"]), tuple(ck["img_size"])


def to_rgb(data: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def run_model(arch: str, img: Image.Image, cam: bool = True) -> dict:
    model, names, size = load_model(arch)
    arr = np.asarray(img.resize(size[::-1], Image.BILINEAR), dtype=np.float32)
    x = torch.from_numpy(arr).permute(2, 0, 1)[None].to(DEVICE)
    t0 = time.time()
    with torch.enable_grad():
        feats = model.forward_features(x).detach().requires_grad_(True)
        logits = model.classify(feats)
        probs = torch.softmax(logits, 1)
        k = int(probs[0].argmax())
        if cam:
            logits[0, k].backward()
    out = dict(arch=arch, names=names, probs=probs[0].detach().cpu().numpy(), base=arr.astype(np.uint8), ms=(time.time() - t0) * 1000)
    if cam:
        w = feats.grad.mean(dim=(2, 3), keepdim=True)
        h = F.relu((w * feats).sum(1, keepdim=True))
        h = F.interpolate(h, size=size, mode="bilinear", align_corners=False)[0, 0]
        out["cam"] = (h / (h.max() + 1e-8)).detach().cpu().numpy()
    return out


def overlay(base: np.ndarray, cam: np.ndarray, alpha: float) -> np.ndarray:
    col = (plt.get_cmap("turbo")(cam)[..., :3] * 255).astype(np.uint8)
    a = (alpha * np.clip(cam * 1.6, 0, 1))[..., None]
    return (base * (1 - a) + col * a).astype(np.uint8)


def uri(arr: np.ndarray, fmt="JPEG") -> str:
    b = io.BytesIO(); Image.fromarray(arr).save(b, fmt, quality=88)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(b.getvalue()).decode()


def esc(x) -> str: return html.escape(str(x))


# ================================================================== DESAIN: situs klinik modern
import streamlit.components.v1 as components

TOOTH = ("M31 6C17 6 8 16 8 31c0 9 3 15 6 25 3 11 3 27 10 39 4 7 10 6 12-2 2-9 3-22 7-22s5 13 7 22c2 8 8 9 12 2 7-12 7-28 10-39 3-10 6-16 6-25C78 16 69 6 55 6c-7 0-9 4-12 4S38 6 31 6Z")
_uid = [0]
_IC = {
 "cam": '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
 "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
 "search": '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.5-4.5"/>',
 "bolt": '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>',
 "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
 "eye": '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
 "layers": '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/><path d="M3 17l9 5 9-5"/>',
 "alert": '<path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.4"/>',
 "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
 "pin": '<path d="M12 21s7-6.2 7-11.5A7 7 0 0 0 5 9.5C5 14.8 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.6"/>',
 "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
}


def ic(name: str, size=20, stroke=2) -> str:
    return (f'<svg class="ic" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="{stroke}" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{_IC[name]}</svg>')



def tooth_svg(color="#2F6BFF", size=64, fill="url(#)", cls="", plain=False) -> str:
    _uid[0] += 1; g = f"tg{_uid[0]}"
    body = "#fff" if plain else f"url(#{g})"
    return (f'<svg class="{cls}" width="{size}" viewBox="0 0 86 104" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><defs>'
            f'<linearGradient id="{g}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#D5E4FF"/></linearGradient></defs>'
            f'<path d="{TOOTH}" fill="{body}" stroke="{color}" stroke-width="4" stroke-linejoin="round"/>'
            f'<path d="M20 24c2-7 8-11 15-11" stroke="{color}" stroke-width="4" stroke-linecap="round" fill="none" opacity=".35"/></svg>')


def logo(dark=False) -> str:
    c = "#fff" if dark else "#0B2E8A"
    return f'<span class="logo">{tooth_svg("#2F6BFF", 34)}<span style="color:{c}">Gigi<b>Lens</b></span></span>'


def ring(p: float, color: str, size=132) -> str:
    r = 54; c = 2 * np.pi * r
    return (f'<svg viewBox="0 0 140 140" width="{size}"><circle cx="70" cy="70" r="{r}" fill="none" stroke="#E6EDFB" stroke-width="13"/>'
            f'<circle class="rg" cx="70" cy="70" r="{r}" fill="none" stroke="{color}" stroke-width="13" stroke-linecap="round" stroke-dasharray="{c * p:.1f} {c:.1f}" transform="rotate(-90 70 70)"/>'
            f'<text x="70" y="78" text-anchor="middle" font-size="30" font-weight="800" fill="#0A1F66" font-family="Outfit,sans-serif">{p * 100:.0f}%</text></svg>')


def bars(names, probs) -> str:
    rows = []
    for i in np.argsort(-probs):
        d = kb(names[i])
        rows.append(f'<div class="bar"><span>{esc(d["name"])}</span><div class="trk"><i style="width:{max(probs[i] * 100, 0.6):.1f}%;background:{d["color"]}"></i></div><b>{probs[i] * 100:.1f}%</b></div>')
    return '<div class="bars">' + "".join(rows) + "</div>"


def chips(items) -> str: return "".join(f'<span class="chip">{esc(i)}</span>' for i in items)
def lis(items) -> str: return "".join(f"<li>{esc(i)}</li>" for i in items)


# ------------------------------------------------------------------ foto contoh dari dataset (opsional, bila folder data ada)
HF_DATASET = "SoftMottionn/Gigilens"
HF_FOLDERS = {"calculus": "Calculus", "caries": "Data caries", "gingivitis": "Gingivitis",
              "hypodontia": "hypodontia", "mouth_ulcer": "Mouth Ulcer",
              "tooth_discoloration": "Tooth Discoloration"}


def hf_photos() -> dict:
    """Ambil satu foto per folder kelas dari dataset publik Hugging Face."""
    import urllib.parse, urllib.request

    out = {}
    for key, folder in HF_FOLDERS.items():
        try:
            url = (f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main/"
                   f"{urllib.parse.quote(folder)}?recursive=true")
            path = None
            for _ in range(10):                                  # daftar file dibagi per halaman
                with urllib.request.urlopen(url, timeout=20) as r:
                    items, link = json.loads(r.read()), r.headers.get("Link", "")
                path = next((i["path"] for i in items
                             if i["type"] == "file"
                             and i["path"].lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                             and not any(x in i["path"].lower() for x in ("augment", "yolo"))), None)
                if path or 'rel="next"' not in link:
                    break
                url = link.split(">")[0].lstrip("<")
            if not path:
                print("[GigiLens] tidak ada foto di folder:", folder)
                continue
            src = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{urllib.parse.quote(path)}"
            with urllib.request.urlopen(src, timeout=20) as r:
                im = Image.open(io.BytesIO(r.read())).convert("RGB")
            im.thumbnail((520, 520))
            b = io.BytesIO(); im.save(b, "JPEG", quality=84)
            out[key] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
        except Exception as e:
            print(f"[GigiLens] gagal mengambil {folder} dari Hugging Face:", e)
    return out


@st.cache_data(show_spinner=False, ttl=3600)
def sample_photos() -> dict:
    out = {}
    sdir = HERE / "assets" / "samples"                      # foto contoh yang ikut di repo (dibuat make_samples.py)
    if sdir.is_dir():
        for f in sorted(sdir.iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                try:
                    im = Image.open(f).convert("RGB"); im.thumbnail((520, 520))
                    b = io.BytesIO(); im.save(b, "JPEG", quality=84)
                    out[key_of(f.stem)] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
                except Exception:
                    pass
        if len(out) >= 4:
            return out
    gabung = {**hf_photos(), **out}
    if gabung:
        return {k: gabung[k] for k in KB if k in gabung}
    for p in [os.environ.get("DATA_DIR", ""), HERE.parent / "data", HERE / "data"]:
        root = Path(p) if p else None
        if not root or not root.is_dir():
            continue
        for cdir in sorted(x for x in root.iterdir() if x.is_dir() and not any(k in x.name.lower() for k in ("augment", "yolo"))):
            files = [f for f in cdir.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png") and not any(k in str(f).lower() for k in ("augment", "yolo"))]
            if files:
                try:
                    im = Image.open(sorted(files)[0]).convert("RGB"); im.thumbnail((520, 520))
                    b = io.BytesIO(); im.save(b, "JPEG", quality=82)
                    out[key_of(cdir.name.replace("Data ", ""))] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
                except Exception:
                    pass
        if out:
            break
    return out


def _find_photo() -> Path | None:
    """Cari foto pembuat (tidak peka huruf besar/kecil): foto.*, foto_pembuat.*, pembuat.*, me.* di folder app atau app/assets."""
    names = {"foto", "foto_pembuat", "pembuat", "me"}
    for folder in (HERE, HERE / "assets"):
        if folder.is_dir():
            for f in sorted(folder.iterdir()):
                if f.is_file() and f.stem.lower() in names and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                    return f
    return None


@st.cache_data(show_spinner=False)
def _load_photo(path: str, mtime: float) -> str | None:
    try:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):                       # PNG transparan: letakkan di atas latar putih
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[-1]); im = bg
        else:
            im = im.convert("RGB")
        im = ImageOps.fit(im, (480, 480), Image.LANCZOS, centering=(0.5, 0.35))
        b = io.BytesIO(); im.save(b, "JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
    except Exception as e:                                       # jangan jatuhkan seluruh halaman
        print("[GigiLens] foto pembuat gagal dibaca:", e)
        return None


def maker_photo() -> str | None:
    f = _find_photo()
    return _load_photo(str(f), f.stat().st_mtime) if f else None


def initials() -> str:
    return "".join(w[0] for w in OWNER.split()[:2]).upper()


def avatar(size=56, radius=18) -> str:
    ph = maker_photo()
    if ph:
        return f'<img class="avimg" src="{ph}" alt="Foto {esc(OWNER)}" style="width:{size}px;height:{size}px;border-radius:{radius}px">'
    return f'<div class="av" role="img" aria-label="Inisial {esc(OWNER)}" style="width:{size}px;height:{size}px;border-radius:{radius}px;font-size:{size * .36:.0f}px">{initials()}</div>'


def maker_section() -> str:
    ph = maker_photo()
    big = (f'<img src="{ph}" alt="Foto {esc(OWNER)}">' if ph else f'<div class="bigav">{initials()}</div>')
    return f"""<div class="sec c" style="padding-top:84px"><span class="kick">Di balik proyek</span><h2>Dibuat <em>oleh</em></h2></div>
    <div class="maker"><div class="mph">{big}</div><div class="mtx"><span class="role">Mahasiswa · Ujian Akhir Machine Learning 2026</span>
      <h3>{esc(OWNER)}</h3><div class="muted">NIM {NIM} · {INSTITUTION}</div>
      <p>GigiLens adalah proyek klasifikasi citra penyakit gigi dan mulut. Dua model deep learning dibandingkan secara adil, hasilnya dijelaskan dengan Grad-CAM, lalu dipasang dalam aplikasi web agar mudah dicoba.</p>
      <div>{chips(['PyTorch', 'Transfer learning', 'Grad-CAM', 'Streamlit'])}</div></div></div>"""


def stepper(n: int) -> str:
    items = ["Unggah foto", "Analisis dua model", "Hasil dan saran"]
    out = []
    for i, t in enumerate(items, 1):
        cls = "done" if i < n else ("now" if i == n else "")
        out.append(f'<div class="st {cls}" role="listitem"><span>{ic("check", 14, 3) if i < n else i}</span>{t}</div>')
    return '<div class="stepper" role="list" aria-label="Langkah pemeriksaan">' + '<i></i>'.join(out) + '</div>'


def best_accuracy() -> str | None:
    try:
        t = pd.read_csv(TABLE_DIR / "perbandingan_model.csv", index_col=0)
        return f"{t['accuracy'].max() * 100:.1f}%"
    except Exception:
        return None


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;600;700;800&family=Fraunces:ital,opsz,wght@1,9..144,400;1,9..144,500;1,9..144,600&family=Inter:wght@400;500;600;700&display=swap');
:root{--navy:#0A1F66;--royal:#0B2E8A;--blue:#2F6BFF;--sky:#7FB0FF;--ice:#EEF3FD;--paper:#F5F8FE;--ink:#0E1B3D;--mute:#5B6B8C;--line:#DDE6F6;--ok:#12A36B;--warn:#F59E0B;--bad:#E5484D}
html,body,.stApp,[class*="css"]{font-family:'Inter',sans-serif}
.stApp{background:#fff;color:var(--ink)}body{overflow-x:hidden}
#MainMenu,footer,header[data-testid="stHeader"],[data-testid="stToolbar"]{display:none!important}
div[data-testid="stMainBlockContainer"]{max-width:1200px;padding:86px 1.5rem 0!important}
h1,h2,h3,h4{font-family:'Outfit',sans-serif!important;color:var(--ink);letter-spacing:-.01em}
a,a:hover{text-decoration:none!important}
.full{margin-left:calc(50% - 50vw);margin-right:calc(50% - 50vw);width:100vw}
.wrap{max-width:1200px;margin:0 auto;padding:0 1.5rem}
/* ---------- navbar tetap ---------- */
.topnav{position:fixed;top:14px;left:0;right:0;z-index:999;pointer-events:none}
.topnav .wrap{pointer-events:auto;display:flex;align-items:center;justify-content:space-between;gap:24px;height:72px;width:calc(100% - 32px);max-width:1200px;margin:0 auto;padding:0 12px 0 24px;
 background:rgba(255,255,255,.95);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border-radius:24px;border:1px solid rgba(255,255,255,.7);box-shadow:0 20px 50px rgba(5,20,70,.3),0 2px 0 rgba(255,255,255,.6) inset}
.logo{display:inline-flex;align-items:center;gap:10px;font:700 1.5rem 'Outfit','Inter',system-ui,sans-serif;white-space:nowrap;letter-spacing:-.01em}.logo b{color:#BBD3FF}
.topnav .logo b{color:var(--blue)}
.links{display:flex;gap:6px;align-items:center}
.links a{position:relative;color:#3A4A6B!important;font-weight:600;font-size:.97rem;padding:11px 20px;border-radius:14px;white-space:nowrap;transition:background .2s,color .2s}
.links a:hover{background:var(--ice);color:var(--royal)!important}
.links a.on{color:var(--blue)!important;background:var(--ice);font-weight:700}
.links a.on:after{content:"";position:absolute;left:50%;bottom:4px;width:18px;height:3px;border-radius:3px;background:var(--blue);transform:translateX(-50%)}
.navcta{display:inline-flex;align-items:center;gap:9px;background:linear-gradient(135deg,#2F6BFF,#1743C7);color:#fff!important;font-weight:700;border-radius:16px;padding:14px 24px;box-shadow:0 10px 24px rgba(47,107,255,.4);font-size:.95rem;white-space:nowrap;transition:transform .2s,box-shadow .2s}
.navcta:hover{transform:translateY(-2px);box-shadow:0 14px 30px rgba(47,107,255,.55)}
.ic{flex:none;vertical-align:middle}
/* ---------- hero ---------- */
.hero{background:radial-gradient(900px 500px at 80% 10%,#2147B8 0,transparent 60%),radial-gradient(600px 400px at 0% 100%,#1A3FA8 0,transparent 60%),linear-gradient(135deg,#0B2E8A,#071A55);color:#fff;position:relative;overflow:hidden;margin-top:-86px;padding:138px 0 128px}
.hero:before,.hero:after{content:"";position:absolute;border:1px solid rgba(127,176,255,.18);border-radius:50%}
.hero:before{width:520px;height:520px;left:-120px;bottom:-200px}.hero:after{width:380px;height:380px;right:30%;top:-170px}
.hgrid{display:grid;grid-template-columns:1.05fr .95fr;gap:44px;align-items:center;position:relative;z-index:1}
.hero h1{color:#fff!important;font-size:4.1rem;line-height:1.05;font-weight:800;margin:0 0 22px}
.hero h1 em{font-style:normal;color:var(--sky)}
.sub{font-size:1.2rem;line-height:1.75;color:#DCE7FF;max-width:560px}.sub b{color:var(--sky);font-weight:600}
.pills{display:flex;flex-wrap:wrap;gap:10px;margin:30px 0}
.pill{display:inline-flex;align-items:center;gap:8px;background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.2);border-radius:999px;padding:10px 16px;font-weight:600;font-size:.88rem;color:#fff;white-space:nowrap}
.pill i{width:20px;height:20px;border-radius:50%;background:var(--blue);display:grid;place-items:center;font-style:normal}
.herocta{display:flex;gap:14px;flex-wrap:wrap}
.btn{display:inline-flex;align-items:center;gap:8px;padding:16px 30px;border-radius:999px;font-weight:700;font-size:1rem;transition:.2s}
.btn.w{background:#fff;color:var(--royal)!important;box-shadow:0 12px 30px rgba(0,0,0,.25)}.btn.w:hover{transform:translateY(-2px)}
.btn.o{border:2px solid rgba(255,255,255,.45);color:#fff!important}.btn.o:hover{background:rgba(255,255,255,.1)}
.btn.b{background:var(--blue);color:#fff!important;box-shadow:0 12px 30px rgba(47,107,255,.4)}
.collage{position:relative;display:grid;grid-template-columns:1fr 1fr;gap:12px;background:var(--royal);padding:0;border-radius:30px;overflow:visible}
.tile{position:relative;height:215px;border-radius:24px;overflow:hidden;background-size:cover;background-position:center;display:grid;place-items:center;box-shadow:0 18px 40px rgba(0,0,0,.28)}
.tile:nth-child(1){border-top-left-radius:44px}.tile:nth-child(2){border-top-right-radius:44px}
.tile .cap{position:absolute;left:14px;top:14px;background:rgba(10,31,102,.82);color:#fff;font-size:.74rem;font-weight:700;padding:5px 12px;border-radius:99px}
.tile.ill{background:linear-gradient(145deg,var(--c1),var(--c2))}
.rate{position:absolute;left:-26px;bottom:-34px;background:#fff;border-radius:22px;padding:16px 22px;box-shadow:0 20px 44px rgba(0,0,0,.28);color:var(--ink);display:flex;gap:14px;align-items:center;z-index:3}
.rico{width:48px;height:48px;border-radius:15px;background:var(--ice);color:var(--blue);display:grid;place-items:center}.rate b{font:800 1.9rem 'Outfit','Inter',system-ui,sans-serif;color:var(--royal);display:block;line-height:1}.rate span{font-size:.8rem;color:var(--mute)}
/* ---------- kartu statistik ---------- */
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:-62px;position:relative;z-index:5}
.stat{background:#fff;border:1px solid var(--line);border-radius:22px;padding:22px 24px;box-shadow:0 18px 44px rgba(10,31,102,.1);display:flex;gap:16px;align-items:center}
.stat .sic{width:56px;height:56px;border-radius:17px;background:var(--ice);color:var(--blue);display:grid;place-items:center;flex:none}
.stat b{display:block;font:800 1.6rem 'Outfit','Inter',system-ui,sans-serif;color:var(--royal);line-height:1.1}.stat span{color:var(--mute);font-size:.86rem}
/* ---------- seksi ---------- */
.sec{padding:84px 0 0}.sec.c{text-align:center}
.kick{display:inline-block;background:var(--ice);color:var(--blue);font-weight:700;font-size:.8rem;letter-spacing:.08em;text-transform:uppercase;padding:7px 16px;border-radius:99px}
.sec h2{font-size:2.6rem;margin:14px 0 10px;font-weight:700}.sec p.lead{color:var(--mute);max-width:640px;line-height:1.7;font-size:1.05rem;margin:0}.sec.c p.lead{margin:0 auto}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin-top:36px}.grid2{display:grid;grid-template-columns:repeat(2,1fr);gap:22px;margin-top:22px}
.cond{background:#fff;border:1px solid var(--line);border-radius:26px;overflow:hidden;transition:.25s;display:block;color:inherit!important;box-shadow:0 8px 28px rgba(10,31,102,.05)}
.cond:hover{transform:translateY(-6px);box-shadow:0 26px 52px rgba(10,31,102,.16)}
.cond .im{height:190px;background-size:cover;background-position:center;display:grid;place-items:center;background-color:var(--c);position:relative}
.cond .im.ill{background:linear-gradient(145deg,var(--c),color-mix(in srgb,var(--c) 55%,#0A1F66))}
.cond .im .tg{position:absolute;left:16px;top:16px;background:#fff;color:var(--c);font-weight:800;font-size:.72rem;padding:5px 12px;border-radius:99px;letter-spacing:.05em;text-transform:uppercase}
.cond .bd{padding:20px 22px 22px}.cond h3{font-size:1.25rem;margin:0 0 6px}.cond p{color:var(--mute);font-size:.92rem;line-height:1.6;margin:0 0 12px}
.cond .more{color:var(--blue);font-weight:700;font-size:.9rem;display:inline-flex;gap:6px;align-items:center}
.feat{background:#fff;border:1px solid var(--line);border-radius:26px;padding:30px;box-shadow:0 10px 32px rgba(10,31,102,.06);transition:.25s}
.feat:hover{transform:translateY(-5px);box-shadow:0 24px 48px rgba(10,31,102,.13)}
.fic{width:62px;height:62px;border-radius:19px;background:linear-gradient(135deg,#2F6BFF,#1743C7);color:#fff;display:grid;place-items:center;margin-bottom:18px;box-shadow:0 12px 26px rgba(47,107,255,.35)}
.feat h3{font-size:1.2rem;margin:0 0 8px}.feat p{color:var(--mute);line-height:1.7;margin:0;font-size:.95rem}
.seeall{text-align:center;margin-top:34px}.btn.line{border:2px solid var(--blue);color:var(--blue)!important}.btn.line:hover{background:var(--ice)}
.dark{background:radial-gradient(800px 400px at 100% 0,#1E4CC0 0,transparent 60%),linear-gradient(135deg,#071A55,#0B2E8A);color:#fff;margin-top:90px;padding:84px 0}
.dark h2,.dark h3{color:#fff!important}.dark p.lead{color:#C9D8FF}.dark .kick{background:rgba(255,255,255,.12);color:#fff}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin-top:40px}
.step{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.16);border-radius:26px;padding:28px;backdrop-filter:blur(8px)}
.step .n{width:46px;height:46px;border-radius:50%;background:var(--blue);display:grid;place-items:center;font:800 1.2rem 'Outfit','Inter',system-ui,sans-serif;margin-bottom:16px;box-shadow:0 0 0 6px rgba(47,107,255,.28)}
.step h3{font-size:1.2rem;margin:0 0 8px}.step p{color:#C9D8FF;line-height:1.65;margin:0;font-size:.95rem}
.mcard{background:#fff;border:1px solid var(--line);border-radius:26px;padding:30px;box-shadow:0 12px 36px rgba(10,31,102,.07);position:relative;overflow:hidden}
.mcard h3{font-size:1.5rem;margin:0 0 4px}.mcard .tagm{color:var(--blue);font-weight:700;font-size:.82rem}
.mcard ul{padding-left:20px;color:var(--mute);line-height:1.9;margin:14px 0 0}
.mcard .big{position:absolute;right:-10px;top:-10px;font:800 7rem 'Outfit','Inter',system-ui,sans-serif;color:#F0F5FF}
details.faq{background:#fff;border:1px solid var(--line);border-radius:18px;margin-bottom:12px;transition:.2s}details.faq[open]{box-shadow:0 14px 34px rgba(10,31,102,.09);border-color:#BBD0FF}
details.faq summary{list-style:none;cursor:pointer;padding:20px 24px;font:600 1.06rem 'Outfit','Inter',system-ui,sans-serif;display:flex;justify-content:space-between;gap:12px;color:var(--ink)}
details.faq summary::-webkit-details-marker{display:none}details.faq summary:after{content:"+";color:var(--blue);font:400 1.6rem 'Inter',system-ui,sans-serif;line-height:1}details.faq[open] summary:after{content:"–"}
details.faq .a{padding:0 24px 22px;color:var(--mute);line-height:1.75}
.cta{background:linear-gradient(135deg,#2F6BFF,#0B2E8A);border-radius:34px;padding:56px 48px;margin-top:84px;color:#fff;display:flex;align-items:center;justify-content:space-between;gap:30px;flex-wrap:wrap;position:relative;overflow:hidden;box-shadow:0 30px 60px rgba(47,107,255,.35)}
.cta:after{content:"";position:absolute;right:-60px;top:-80px;width:340px;height:340px;border-radius:50%;border:1px solid rgba(255,255,255,.25)}
.cta h2{color:#fff!important;font-size:2.3rem;margin:0 0 8px}.cta p{color:#DCE7FF;margin:0;max-width:520px;line-height:1.6}
.foot{background:#061441;color:#9DB0E0;margin-top:90px;padding:64px 0 26px}
.fg{display:grid;grid-template-columns:1.5fr 1fr 1fr 1.2fr;gap:36px}.foot h5{color:#fff;font:700 1.02rem 'Outfit','Inter',system-ui,sans-serif;margin:0 0 14px}
.foot a{display:block;color:#9DB0E0!important;padding:5px 0;font-size:.94rem}.foot a:hover{color:#fff!important}.foot p{font-size:.92rem;line-height:1.7;margin:12px 0 0}
.fb{border-top:1px solid rgba(255,255,255,.1);margin-top:40px;padding-top:22px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;font-size:.84rem}
.fab{position:fixed;right:26px;bottom:26px;z-index:998;width:64px;height:64px;border-radius:50%;background:var(--blue);display:grid;place-items:center;box-shadow:0 0 0 8px rgba(47,107,255,.2),0 16px 34px rgba(47,107,255,.5);animation:pu 2.4s infinite;}
@keyframes pu{50%{box-shadow:0 0 0 16px rgba(47,107,255,.08),0 16px 34px rgba(47,107,255,.5)}}
/* ---------- header halaman dalam ---------- */
.phead{background:linear-gradient(135deg,#0B2E8A,#071A55);color:#fff;margin-top:-86px;padding:136px 0 100px;position:relative;overflow:hidden}
.phead:after{content:"";position:absolute;right:-90px;top:-110px;width:420px;height:420px;border-radius:50%;border:1px solid rgba(127,176,255,.2)}
.phead h1{color:#fff!important;font-size:3rem;margin:14px 0 8px}.phead p{color:#C9D8FF;max-width:620px;line-height:1.7;font-size:1.05rem;margin:0}.phead .kick{background:rgba(255,255,255,.12);color:#fff}
.st-key-sheet{margin-top:-52px;position:relative;z-index:3}
/* ---------- hasil ---------- */
.card{background:#fff;border:1px solid var(--line);border-radius:24px;padding:26px;box-shadow:0 14px 40px rgba(10,31,102,.07);height:100%}
.card h4{margin:0 0 8px;font-size:1.12rem}.muted,.card p{color:var(--mute);line-height:1.65;font-size:.94rem}
.st-key-upcard{background:#fff;border:1px solid var(--line);border-radius:24px;padding:26px;box-shadow:0 14px 40px rgba(10,31,102,.07)}
.res{background:#fff;border:1px solid var(--line);border-top:7px solid var(--c);border-radius:26px;padding:28px;box-shadow:0 24px 54px rgba(10,31,102,.12);height:100%}
.res .l{font-size:.76rem;letter-spacing:.12em;text-transform:uppercase;color:var(--mute);font-weight:700}
.res h2{font-size:2rem;margin:4px 0 12px}.res .top{display:flex;gap:20px;align-items:center}
.badge{display:inline-block;background:var(--c);color:#fff;font-weight:700;font-size:.78rem;padding:6px 14px;border-radius:99px}
.warnbox{background:#FFF7E0;border:1px solid #F7D98A;border-radius:14px;padding:12px 16px;font-size:.9rem;color:#6A4B00;margin-top:14px}
.chip{display:inline-block;background:var(--ice);color:var(--royal);border-radius:99px;padding:5px 13px;font-size:.8rem;font-weight:600;margin:3px 4px 3px 0}
ul.cl{margin:8px 0 0;padding-left:20px;color:var(--mute);line-height:1.85;font-size:.94rem}
.doc{background:var(--ice);border:1px solid #CFDDFB;border-radius:16px;padding:15px 18px;font-size:.93rem;line-height:1.65;margin-top:14px}
.bars{display:grid;gap:13px}.bar{display:grid;grid-template-columns:170px 1fr 56px;gap:12px;align-items:center;font-size:.9rem}
.trk{background:#E8EEFB;height:12px;border-radius:99px;overflow:hidden}.trk i{display:block;height:100%;border-radius:99px}.bar b{text-align:right}
table.cmp{width:100%;border-collapse:collapse;font-size:.9rem}table.cmp th{text-align:left;color:var(--mute);font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;padding:6px 8px}
table.cmp td{padding:10px 8px;border-top:1px solid var(--line)}.ok{color:var(--ok);font-weight:700}.no{color:var(--bad);font-weight:700}
.tip{display:flex;gap:12px;margin:13px 0;font-size:.92rem}.tip i{flex:none;width:30px;height:30px;border-radius:10px;background:var(--ice);color:var(--blue);display:grid;place-items:center;font-style:normal;font-weight:800}
.member{display:flex;gap:16px;align-items:center}.av{width:60px;height:60px;border-radius:18px;background:linear-gradient(135deg,#0B2E8A,#2F6BFF);color:#fff;display:grid;place-items:center;font:800 1.25rem 'Outfit','Inter',system-ui,sans-serif}
details.dd{background:#fff;border:1px solid var(--line);border-radius:24px;margin-bottom:14px;overflow:hidden;box-shadow:0 8px 28px rgba(10,31,102,.05)}
details.dd[open]{box-shadow:0 20px 44px rgba(10,31,102,.12)}
details.dd summary{list-style:none;cursor:pointer;display:flex;align-items:center;gap:18px;padding:20px 24px;border-left:8px solid var(--c)}
details.dd summary::-webkit-details-marker{display:none}details.dd summary b{font:700 1.25rem 'Outfit','Inter',system-ui,sans-serif}details.dd summary small{display:block;color:var(--mute);margin-top:3px;font-size:.9rem}
details.dd summary:after{content:"+";margin-left:auto;color:var(--blue);font:400 1.9rem 'Inter',system-ui,sans-serif}details.dd[open] summary:after{content:"–"}
details.dd .in{padding:6px 28px 26px;display:grid;grid-template-columns:repeat(3,1fr);gap:24px}details.dd h4{font-size:1rem;margin:0 0 4px}
[data-testid="stFileUploaderDropzone"]{background:var(--paper);border:2px dashed #9DBBFF;border-radius:20px;padding:30px}
button[data-baseweb="tab"]{font-weight:700}
.stDownloadButton>button{background:linear-gradient(135deg,#2F6BFF,#1F55E0);color:#fff;border:none;border-radius:999px;font-weight:700;padding:.75rem 1.7rem}
div[data-testid="stRadio"] [role="radiogroup"] label{background:#fff;border:1px solid var(--line);border-radius:999px;padding:6px 18px;margin-right:6px}
div[data-testid="stRadio"] label > div:first-child{display:none}
div[data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child{display:none}
div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked){background:var(--royal);border-color:var(--royal)}
div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p{color:#fff}
@media(max-width:900px){div[data-testid="stMainBlockContainer"]{padding-top:140px!important}.topnav{top:8px}.topnav .wrap{height:auto;flex-wrap:wrap;padding:10px 12px 8px;gap:6px 10px;width:calc(100% - 16px);border-radius:20px}.links{order:3;width:100%;overflow-x:auto;gap:2px}.links a{padding:9px 14px}.navcta{padding:10px 16px}.hero,.phead{margin-top:-134px;padding-top:170px}.hgrid,.grid3,.grid2,.steps,.stats,.fg,details.dd .in{grid-template-columns:1fr}.hero h1{font-size:2.5rem}.sec h2{font-size:2rem}.tile{height:150px}.rate{left:6px}.bar{grid-template-columns:110px 1fr 50px}.cta{padding:36px 26px}.phead h1{font-size:2.2rem}}
.avimg{object-fit:cover;display:block;flex:none;box-shadow:0 8px 20px rgba(10,31,102,.2)}
.maker{display:grid;grid-template-columns:300px 1fr;gap:44px;align-items:center;background:#fff;border:1px solid var(--line);border-radius:34px;padding:34px;margin-top:34px;box-shadow:0 24px 60px rgba(10,31,102,.1);position:relative;overflow:hidden}
.maker:before{content:"";position:absolute;right:-90px;top:-90px;width:300px;height:300px;border-radius:50%;background:var(--ice)}
.mph{position:relative}.mph img,.bigav{width:100%;aspect-ratio:1;object-fit:cover;border-radius:28px;display:block;box-shadow:0 22px 44px rgba(10,31,102,.25),0 0 0 8px var(--ice)}
.bigav{background:linear-gradient(135deg,#0B2E8A,#2F6BFF);color:#fff;display:grid;place-items:center;font:800 5rem 'Outfit','Inter',system-ui,sans-serif}
.mtx{position:relative}.mtx h3{font-size:2.2rem;margin:8px 0 4px}.mtx p{color:var(--mute);line-height:1.75;margin:16px 0;max-width:560px}
.role{display:inline-block;background:var(--ice);color:var(--blue);font-weight:700;font-size:.8rem;padding:6px 14px;border-radius:99px}
.byline{display:flex;align-items:center;gap:12px;margin-top:26px;color:#DCE7FF;font-size:.92rem}.byline b{color:#fff}
.byline .avimg,.byline .av{box-shadow:0 0 0 3px rgba(255,255,255,.3)}
.stepper{display:flex;align-items:center;gap:12px;background:#fff;border:1px solid var(--line);border-radius:999px;padding:12px 22px;box-shadow:0 14px 40px rgba(10,31,102,.08);margin-bottom:22px;flex-wrap:wrap}
.stepper i{flex:1;height:2px;background:var(--line);min-width:20px}
.st{display:flex;align-items:center;gap:10px;font-weight:600;font-size:.92rem;color:var(--mute)}
.st span{width:30px;height:30px;border-radius:50%;background:var(--ice);color:var(--mute);display:grid;place-items:center;font-weight:800;font-size:.85rem}
.st.now{color:var(--ink)}.st.now span{background:var(--blue);color:#fff;box-shadow:0 0 0 5px rgba(47,107,255,.2)}
.st.done span{background:var(--ok);color:#fff}.st.done{color:var(--ink)}
.alert{display:flex;gap:12px;background:#FFF1F0;border:1px solid #F7C4C0;border-radius:16px;padding:13px 16px;font-size:.88rem;color:#7A1F1A;line-height:1.55;margin-top:14px}
.alert svg{flex:none;color:var(--bad);margin-top:2px}
.demo{color:var(--mute);font-size:.88rem;margin:14px 0 6px;font-weight:600}
a:focus-visible,button:focus-visible,summary:focus-visible,[role="tab"]:focus-visible{outline:3px solid #FFB020!important;outline-offset:3px;border-radius:10px}
.cond,.feat,.dz,.btn,.navcta,.links a{cursor:pointer}
div[data-testid="stMainBlockContainer"]{animation:fin .45s ease}@keyframes fin{from{opacity:0}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media(max-width:900px){.maker{grid-template-columns:1fr;padding:24px;gap:24px}.mph{max-width:240px}.mtx h3{font-size:1.7rem}}
/* ---------- responsif HP ---------- */
@media(max-width:900px){
.sec{padding-top:56px}.sec h2{font-size:1.7rem}.sec p.lead{font-size:.98rem}.dark{padding:56px 0;margin-top:56px}.grid3{gap:14px;margin-top:26px}.grid2{gap:14px}
.stats{grid-template-columns:1fr 1fr;gap:12px;margin-top:-40px}.stat{padding:14px;gap:10px;border-radius:18px}.stat .sic{width:42px;height:42px;border-radius:13px}.stat b{font-size:1.15rem}.stat span{font-size:.76rem}
.cgrid{grid-template-columns:1fr 1fr!important;gap:12px}.cgrid .cond{border-radius:20px}.cgrid .cond .im{height:108px}.cgrid .cond .im .tg{left:8px;top:8px;font-size:.6rem;padding:3px 8px}
.cgrid .cond .bd{padding:12px 14px 14px}.cgrid .cond h3{font-size:.98rem;margin:0 0 4px}.cgrid .cond p{display:none}.cgrid .cond .more{font-size:.82rem}
.g2m{grid-template-columns:1fr 1fr!important}.g2m .card{padding:16px}.g2m .card h4{font-size:1rem}
.herocta .btn{flex:1 1 100%;justify-content:center}.btn{padding:15px 24px}
.links a{padding:11px 14px}
.fab{width:54px;height:54px;right:16px;bottom:16px}
.fg{grid-template-columns:1fr 1fr;gap:26px}.fg>div:first-child,.fg>div:last-child{grid-column:1/-1}.fb{flex-direction:column}
.stepper{border-radius:22px;padding:14px 10px;gap:4px;flex-wrap:nowrap;justify-content:space-between}.stepper i{display:none}
.st{flex-direction:column;text-align:center;font-size:.74rem;gap:6px;flex:1;line-height:1.25}.st span{width:30px;height:30px}
details.dd summary{gap:12px;padding:16px 16px}details.dd summary svg{flex:none;width:34px}details.dd summary b{font-size:1.02rem}details.dd summary small{font-size:.82rem}details.dd .in{padding:4px 18px 20px}
details.faq summary{padding:16px 18px;font-size:1rem}details.faq .a{padding:0 18px 18px}
.res{padding:20px}.res .top{gap:14px}.res h2{font-size:1.6rem}.card{padding:20px;border-radius:20px}.st-key-upcard{padding:18px;border-radius:20px}
.maker{padding:20px;border-radius:26px}.cta{margin-top:56px;padding:30px 22px;border-radius:26px}.cta h2{font-size:1.6rem}.cta .btn{width:100%;justify-content:center}
.phead{padding-bottom:84px}.phead h1{font-size:2rem}.rate{padding:12px 16px;bottom:-26px}.rate b{font-size:1.4rem}
.bar{grid-template-columns:96px 1fr 46px;font-size:.82rem}table.cmp{font-size:.8rem}.stat b{white-space:nowrap;font-size:1.02rem}div[data-testid="stAlert"]{margin-top:14px}.mph{max-width:170px}
}
@media(max-width:640px){
.st-key-upcard div[data-testid="stHorizontalBlock"]{flex-direction:row!important;flex-wrap:wrap!important;gap:8px!important}
.st-key-upcard div[data-testid="stColumn"]{min-width:calc(33% - 8px)!important;flex:1 1 30%!important;width:auto!important}
.st-key-upcard button{padding:.4rem .5rem;font-size:.85rem}
}
/* ======== PREMIUM LAYER ======== */
:root{--navy:#081437;--royal:#0E2A78;--blue:#3569FF;--ice:#EEF2FC;--paper:#F6F8FC;--line:#E3E9F5;--gold:#C9A961;--serif:'Fraunces',Georgia,'Times New Roman',serif;--ease:cubic-bezier(.2,.7,.2,1)}
html{scroll-behavior:smooth}
::selection{background:#3569FF;color:#fff}
body{-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
::-webkit-scrollbar{width:10px;height:10px}::-webkit-scrollbar-thumb{background:#C9D5F0;border-radius:99px;border:2px solid #fff}
h1,h2,h3,h4{letter-spacing:-.025em}
.hero h1 em,.sec h2 em,.cta h2 em,.dark h2 em{font-family:var(--serif)!important;font-style:italic;font-weight:500;letter-spacing:-.02em}
.sec h2 em{color:var(--blue)}.dark h2 em{color:#9CC0FF}.cta h2 em{color:#CFE0FF}
/* navbar */
.topnav .wrap{height:66px;border-radius:999px;padding:0 9px 0 24px;background:rgba(255,255,255,.8);backdrop-filter:saturate(180%) blur(22px);-webkit-backdrop-filter:saturate(180%) blur(22px);border:1px solid rgba(255,255,255,.6);box-shadow:0 1px 0 rgba(255,255,255,.9) inset,0 22px 44px -14px rgba(4,12,48,.5),0 0 0 1px rgba(8,20,55,.05)}
.links a{font-size:.92rem;padding:10px 19px;border-radius:999px;color:#44527A!important}
.links a:hover{background:rgba(8,20,55,.06);color:var(--navy)!important}
.links a.on{background:#0B1B4D;color:#fff!important}.links a.on:after{display:none}
.navcta{border-radius:999px;background:linear-gradient(180deg,#4F80FF,#2850E0);box-shadow:0 1px 0 rgba(255,255,255,.4) inset,0 12px 24px -8px rgba(53,105,255,.7);padding:13px 23px}
/* tombol: kilau saat hover */
.btn,.navcta{position:relative;overflow:hidden}
.btn:after,.navcta:after{content:"";position:absolute;inset:0;background:linear-gradient(110deg,transparent 35%,rgba(255,255,255,.45) 50%,transparent 65%);transform:translateX(-130%);transition:transform .8s var(--ease);pointer-events:none}
.btn:hover:after,.navcta:hover:after{transform:translateX(130%)}
/* hero */
.hero{background:radial-gradient(1000px 560px at 78% -10%,rgba(63,110,255,.55),transparent 62%),radial-gradient(700px 500px at 0% 110%,rgba(34,211,238,.14),transparent 60%),linear-gradient(160deg,#0A1B4D 0%,#060F2E 100%);padding:146px 0 140px}
.gridbg,.phead:before{position:absolute;inset:0;background-image:linear-gradient(rgba(255,255,255,.05) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.05) 1px,transparent 1px);background-size:56px 56px;-webkit-mask-image:radial-gradient(ellipse 70% 80% at 70% 30%,#000 0,transparent 75%);mask-image:radial-gradient(ellipse 70% 80% at 70% 30%,#000 0,transparent 75%);pointer-events:none}
.phead:before{content:"";border:0;border-radius:0;width:auto;height:auto;left:0;bottom:0}
.phead{background:radial-gradient(800px 400px at 85% -20%,rgba(63,110,255,.5),transparent 62%),linear-gradient(160deg,#0A1B4D,#060F2E)}
.eyebrow{display:inline-flex;align-items:center;gap:10px;font-size:.78rem;font-weight:600;letter-spacing:.14em;text-transform:uppercase;color:#CFE0FF;border:1px solid rgba(255,255,255,.2);background:rgba(255,255,255,.06);padding:8px 16px;border-radius:99px;margin-bottom:26px}
.eyebrow i{width:7px;height:7px;border-radius:50%;background:var(--gold);box-shadow:0 0 0 4px rgba(201,169,97,.2)}
.hero h1{font-size:4.5rem;line-height:1.02;letter-spacing:-.04em;margin-bottom:24px}
.hero h1 em{background:linear-gradient(100deg,#8FB8FF,#E1ECFF 65%,#fff);-webkit-background-clip:text;background-clip:text;color:transparent;padding-right:.08em}
.sub{font-size:1.18rem;color:#C9D8FF}
.pill{background:rgba(255,255,255,.06);border-color:rgba(255,255,255,.16);backdrop-filter:blur(6px)}
.btn.w{box-shadow:0 18px 36px -10px rgba(0,0,0,.5)}
.collage{background:transparent;gap:16px;margin-bottom:30px}
.tile{border-radius:28px!important;box-shadow:0 34px 60px -24px rgba(0,0,0,.65),0 0 0 1px rgba(255,255,255,.14) inset}
.tile:nth-child(even){transform:translateY(30px)}
.tile .cap{background:rgba(255,255,255,.14);backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,.25);font-weight:600;letter-spacing:.02em}
.flt{position:absolute;right:-12px;top:-18px;z-index:4;display:flex;align-items:center;gap:9px;background:rgba(255,255,255,.14);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border:1px solid rgba(255,255,255,.3);color:#fff;font-weight:600;font-size:.82rem;padding:10px 16px;border-radius:99px;box-shadow:0 14px 30px -10px rgba(0,0,0,.5)}
.flt i{width:8px;height:8px;border-radius:50%;background:#34D399;box-shadow:0 0 0 0 rgba(52,211,153,.6);animation:ping 2s infinite}
@keyframes ping{70%{box-shadow:0 0 0 9px rgba(52,211,153,0)}100%{box-shadow:0 0 0 0 rgba(52,211,153,0)}}
.rate{border-radius:20px;box-shadow:0 28px 50px -14px rgba(0,0,0,.5)}
.hgrid>div:first-child{animation:up .9s var(--ease) both}.collage{animation:up 1s .12s var(--ease) both}
@keyframes up{from{opacity:0;transform:translateY(22px)}}
/* statistik + marquee */
.stat{border-radius:20px;border:1px solid rgba(8,20,55,.06);box-shadow:0 1px 2px rgba(8,20,55,.04),0 28px 50px -22px rgba(8,20,55,.28);transition:transform .3s var(--ease)}
.stat:hover{transform:translateY(-3px)}
.stat .sic{background:linear-gradient(135deg,#EEF3FF,#fff);border:1px solid var(--line)}
.marq{margin:56px 0 0;overflow:hidden;-webkit-mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent);mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent)}
.mq{display:flex;width:max-content;gap:48px;animation:mq 42s linear infinite}
.mq span{display:inline-flex;align-items:center;gap:12px;font:600 1.05rem 'Outfit','Inter',system-ui,sans-serif;color:#7C89A8;white-space:nowrap;letter-spacing:-.01em}
.mq span i{width:8px;height:8px;border-radius:50%}
@keyframes mq{to{transform:translateX(-50%)}}
/* seksi */
.sec h2{font-size:2.9rem;line-height:1.08;letter-spacing:-.035em;font-weight:700}
.kick{background:transparent;border:1px solid var(--line);color:var(--royal);letter-spacing:.14em;font-size:.72rem;padding:8px 16px;display:inline-flex;align-items:center;gap:9px}
.kick:before{content:"";width:6px;height:6px;border-radius:50%;background:var(--gold)}
.dark .kick,.phead .kick{border-color:rgba(255,255,255,.22);color:#DCE7FF;background:rgba(255,255,255,.05)}
.cond{border-radius:24px;box-shadow:0 1px 2px rgba(8,20,55,.04);transition:transform .35s var(--ease),box-shadow .35s var(--ease),border-color .35s}
.cond:hover{transform:translateY(-7px);box-shadow:0 36px 60px -26px rgba(8,20,55,.4);border-color:color-mix(in srgb,var(--c) 45%,#fff)}
.cond .im:after{content:"";position:absolute;inset:0;background:linear-gradient(180deg,transparent 50%,rgba(8,20,55,.4))}
.cond .im .tg{z-index:1;background:rgba(255,255,255,.94);box-shadow:0 6px 16px -6px rgba(0,0,0,.3)}
.cond .im svg{z-index:1;filter:drop-shadow(0 14px 20px rgba(0,0,0,.25))}
.cond .more{transition:gap .25s}.cond:hover .more{gap:11px}
.feat{background:linear-gradient(180deg,#fff,#F9FBFF);box-shadow:0 1px 2px rgba(8,20,55,.04);border-radius:24px;transition:transform .35s var(--ease),box-shadow .35s var(--ease)}
.feat:hover{box-shadow:0 36px 60px -26px rgba(8,20,55,.3)}
.fic{background:var(--ice);color:var(--blue);box-shadow:none;border:1px solid #D7E2FA;border-radius:18px;transition:.3s}
.feat:hover .fic{background:var(--blue);color:#fff;border-color:var(--blue);box-shadow:0 14px 28px -8px rgba(53,105,255,.6)}
.dark{background:radial-gradient(900px 420px at 100% 0,rgba(63,110,255,.45),transparent 60%),radial-gradient(600px 300px at 0 100%,rgba(201,169,97,.12),transparent 60%),linear-gradient(160deg,#0A1B4D,#060F2E)}
.step{background:linear-gradient(180deg,rgba(255,255,255,.09),rgba(255,255,255,.03));border:1px solid rgba(255,255,255,.12);box-shadow:0 1px 0 rgba(255,255,255,.12) inset;transition:transform .35s var(--ease)}
.step:hover{transform:translateY(-5px)}
.step .n{width:54px;height:54px;background:transparent;border:1px solid rgba(201,169,97,.75);color:#EBD9A8;font-family:var(--serif);font-style:italic;font-weight:500;font-size:1.6rem;box-shadow:0 0 0 6px rgba(201,169,97,.08)}
.mcard{border-radius:24px;box-shadow:0 1px 2px rgba(8,20,55,.04);transition:transform .35s var(--ease),box-shadow .35s var(--ease)}
.mcard:hover{transform:translateY(-5px);box-shadow:0 36px 60px -26px rgba(8,20,55,.3)}
.mcard .big{font-family:var(--serif);font-style:italic;font-weight:500;color:#EDF2FF;font-size:8rem;line-height:1}
details.faq{border-radius:18px;box-shadow:0 1px 2px rgba(8,20,55,.03)}
.cta{background:radial-gradient(520px 320px at 92% 0,rgba(255,255,255,.2),transparent 60%),linear-gradient(135deg,#3569FF,#0E2A78);border-radius:32px;box-shadow:0 40px 70px -28px rgba(53,105,255,.6)}
.maker{border-radius:32px;box-shadow:0 1px 2px rgba(8,20,55,.04),0 40px 70px -34px rgba(8,20,55,.35)}
.mph img,.bigav{box-shadow:0 28px 50px -18px rgba(8,20,55,.5),0 0 0 8px var(--ice),0 0 0 9px #D7E2FA}
.role{background:transparent;border:1px solid #D7E2FA}
/* footer */
.foot{background:linear-gradient(180deg,#07123A,#040B24);border-top:1px solid rgba(201,169,97,.35);position:relative;overflow:hidden}
.fwm{font-family:'Outfit','Inter',system-ui,sans-serif;font-weight:800;font-size:clamp(4rem,15vw,12.5rem);line-height:.85;letter-spacing:-.05em;text-align:center;margin-top:30px;background:linear-gradient(180deg,rgba(255,255,255,.13),rgba(255,255,255,0) 85%);-webkit-background-clip:text;background-clip:text;color:transparent;user-select:none;white-space:nowrap}
.fb{margin-top:6px;padding-right:84px}
.fab{background:linear-gradient(180deg,#4F80FF,#2850E0)}
/* kartu hasil + widget */
.card,.st-key-upcard{border-radius:22px;box-shadow:0 1px 2px rgba(8,20,55,.04),0 30px 54px -30px rgba(8,20,55,.28)}
.res{border-radius:24px;border-top-width:5px;box-shadow:0 1px 2px rgba(8,20,55,.04),0 40px 70px -32px rgba(8,20,55,.38)}
.stepper{box-shadow:0 1px 2px rgba(8,20,55,.04),0 24px 44px -24px rgba(8,20,55,.3)}
.st.now span{background:linear-gradient(180deg,#4F80FF,#2850E0)}
[data-testid="stFileUploaderDropzone"]{background:linear-gradient(180deg,#F8FAFF,#fff);border:1.5px dashed #9DB6F5;border-radius:18px;transition:.25s}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--blue);background:#F2F6FF}
.stButton>button{border-radius:999px;border:1px solid var(--line);font-weight:600;transition:.25s}
.stButton>button:hover{border-color:var(--blue);color:var(--blue);transform:translateY(-1px);box-shadow:0 10px 20px -10px rgba(53,105,255,.5)}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--blue)}
div[data-baseweb="tab-highlight"]{background:var(--blue)!important;height:3px!important;border-radius:3px}
details.dd{border-radius:22px}details.dd summary{border-left-width:6px}
@media(max-width:900px){
.hero{padding-top:176px;padding-bottom:110px}.hero h1{font-size:2.75rem;letter-spacing:-.035em}.eyebrow{font-size:.66rem;letter-spacing:.1em;padding:7px 13px;margin-bottom:18px}
.topnav .wrap{border-radius:24px;padding:10px 12px 8px;height:auto}.links a.on{padding:9px 14px}
.tile:nth-child(even){transform:none}.collage{margin-bottom:34px;gap:10px}.flt{right:4px;top:-16px;font-size:.74rem;padding:8px 13px}
.sec h2{font-size:2rem}.mcard .big{font-size:6rem}.fwm{font-size:21vw;margin-top:18px}.marq{margin-top:36px}.mq{gap:30px}
}

/* ======== POLES V2 ======== */
.topnav .wrap{background:rgba(255,255,255,.97);border-color:rgba(255,255,255,.9)}
.res{border-top:1px solid var(--line);position:relative;overflow:hidden}
.res:before{content:"";position:absolute;left:0;right:0;top:0;height:6px;background:linear-gradient(90deg,var(--c),color-mix(in srgb,var(--c) 55%,#fff))}
.st-key-slidebox{background:#fff;border:1px solid var(--line);border-radius:24px;padding:22px 22px 8px;box-shadow:0 1px 2px rgba(8,20,55,.04),0 30px 54px -30px rgba(8,20,55,.28)}
.st-key-slidebox [data-testid="stCaptionContainer"]{text-align:center;padding-top:6px}
details.dd summary{border-left:0;padding:20px 24px}
details.dd summary svg{box-sizing:content-box;width:34px;padding:11px 12px;border-radius:18px;background:color-mix(in srgb,var(--c) 11%,#fff);border:1px solid color-mix(in srgb,var(--c) 28%,#fff)}
details.dd[open] summary{background:linear-gradient(180deg,color-mix(in srgb,var(--c) 7%,#fff),#fff)}
details.dd[open]{border-color:color-mix(in srgb,var(--c) 35%,#fff)}
.bestline{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin-top:6px}.bestline h3{margin:0;font-size:1.7rem}
.mgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:22px 0 24px}
.mt{background:#fff;border:1px solid var(--line);border-radius:20px;padding:20px 22px;box-shadow:0 1px 2px rgba(8,20,55,.04),0 24px 44px -28px rgba(8,20,55,.3)}
.mt span{display:block;color:var(--mute);font-size:.78rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase}
.mt b{display:block;font:800 2.1rem 'Outfit','Inter',system-ui,sans-serif;color:var(--royal);letter-spacing:-.03em;margin-top:6px}
.tw{overflow-x:auto;border:1px solid var(--line);border-radius:20px;background:#fff;box-shadow:0 24px 44px -32px rgba(8,20,55,.3)}
table.rt{width:100%;border-collapse:collapse;font-size:.94rem;min-width:520px}
table.rt th{background:var(--paper);color:var(--mute);font-size:.72rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;text-align:right;padding:14px 18px}
table.rt th:first-child,table.rt td.mn{text-align:left}
table.rt td{padding:15px 18px;text-align:right;border-top:1px solid var(--line);font-variant-numeric:tabular-nums;color:var(--ink)}
table.rt td.mn{font-weight:700}table.rt td.mn em{font-style:normal;margin-left:10px;background:#E6F7EF;color:#0B7B55;font-size:.68rem;font-weight:700;padding:3px 9px;border-radius:99px;letter-spacing:.04em;text-transform:uppercase}
table.rt td.top{color:#0B7B55;font-weight:800}
.subh{font-size:1.2rem;margin:30px 0 12px}
@media(max-width:900px){.mgrid{grid-template-columns:1fr 1fr;gap:12px}.mt{padding:14px 16px}.mt b{font-size:1.5rem}.st-key-slidebox{padding:14px 14px 4px}details.dd summary svg{width:26px;padding:9px 10px}}

.bar{grid-template-columns:136px 1fr 52px}
/* ======== ANIMASI: WEB HIDUP ======== */
@property --v{syntax:'<integer>';initial-value:0;inherits:false}
.cnt{--v:var(--t,0);counter-reset:n var(--v);animation:count 1.8s .6s cubic-bezier(.2,.7,.2,1) backwards}
.cnt:before{content:counter(n)}
@keyframes count{from{--v:0}}
/* hero: masuk bertahap */
.hgrid>div:first-child{animation:none}
.hgrid>div:first-child>*{animation:up .9s var(--ease) both}
.hgrid>div:first-child>:nth-child(1){animation-delay:.05s}.hgrid>div:first-child>:nth-child(2){animation-delay:.15s}.hgrid>div:first-child>:nth-child(3){animation-delay:.28s}
.hgrid>div:first-child>:nth-child(4){animation-delay:.4s}.hgrid>div:first-child>:nth-child(5){animation-delay:.52s}.hgrid>div:first-child>:nth-child(6){animation-delay:.64s}
.collage{animation:none}
.collage>.tile{animation:up 1s var(--ease) both,bob 6s ease-in-out infinite}
.collage>.tile:nth-child(1){animation-delay:.15s,1.2s}.collage>.tile:nth-child(2){animation-delay:.3s,2s}.collage>.tile:nth-child(3){animation-delay:.45s,.4s}.collage>.tile:nth-child(4){animation-delay:.6s,2.8s}
@keyframes bob{50%{translate:0 -10px}}
.rate{animation:up 1s .8s var(--ease) both,bob 7s 2s ease-in-out infinite}
.flt{animation:up 1s 1s var(--ease) both}
.gridbg{animation:gridmove 14s linear infinite}@keyframes gridmove{to{background-position:56px 56px}}
.hero h1 em{background-size:220% 100%;animation:shimmer 5s ease-in-out infinite alternate}@keyframes shimmer{to{background-position:100% 0}}
/* ilustrasi di tile */
.tile.ill svg{animation:tilt 5s ease-in-out infinite}@keyframes tilt{50%{rotate:-5deg;scale:1.06}}
.tile.ill:nth-child(3) svg{animation-delay:-1.5s}.tile.ill:nth-child(4) svg{animation-delay:-3s}
.pc{transform-origin:60px 60px;animation:hpulse 2.6s ease-in-out infinite}.pc.p2{animation-delay:.25s}.pc.p3{animation-delay:.5s}
@keyframes hpulse{50%{transform:scale(1.14)}}
.scan{position:absolute;left:0;right:0;height:46px;top:-46px;background:linear-gradient(180deg,transparent,rgba(160,200,255,.55),transparent);border-bottom:2px solid rgba(190,220,255,.9);animation:scan 3.2s ease-in-out infinite}
@keyframes scan{0%{top:-46px;opacity:0}15%{opacity:1}85%{opacity:1}100%{top:100%;opacity:0}}
/* mikro-interaksi */
.ic{transition:translate .25s var(--ease)}.btn:hover .ic,.cond:hover .more .ic,.navcta:hover .ic{translate:4px 0}
.cond:hover .im svg{animation:wig .7s ease}@keyframes wig{30%{rotate:-7deg}60%{rotate:6deg}}
.marq:hover .mq{animation-play-state:paused}
.step .n{animation:ringp 3.2s ease-in-out infinite}@keyframes ringp{50%{box-shadow:0 0 0 12px rgba(201,169,97,0)}}
.cta .btn{animation:cpulse 2.8s ease-in-out infinite}@keyframes cpulse{50%{box-shadow:0 12px 30px rgba(0,0,0,.25),0 0 0 10px rgba(255,255,255,.12)}}
details.faq[open] .a,details.dd[open] .in{animation:fadeIn .5s var(--ease)}@keyframes fadeIn{from{opacity:0;translate:0 -8px}}
/* hasil pemeriksaan */
.res{animation:up .8s var(--ease) both}.st-key-slidebox{animation:up .8s .1s var(--ease) both}
.rg{animation:draw 1.5s .2s var(--ease) both}@keyframes draw{from{stroke-dasharray:0 400}}
.trk i{animation:grow 1.1s .15s var(--ease) both}.bar:nth-child(2) .trk i{animation-delay:.25s}.bar:nth-child(3) .trk i{animation-delay:.35s}.bar:nth-child(4) .trk i{animation-delay:.45s}.bar:nth-child(5) .trk i{animation-delay:.55s}.bar:nth-child(6) .trk i{animation-delay:.65s}
@keyframes grow{from{width:0}}
.stepper .st.done span{animation:pop .5s var(--ease)}@keyframes pop{from{scale:.4;opacity:0}60%{scale:1.2}}
[data-testid="stFileUploaderDropzone"]{animation:dz 3s ease-in-out infinite}@keyframes dz{50%{box-shadow:0 0 0 7px rgba(53,105,255,.08)}}
/* muncul saat di-scroll (browser yang mendukung; lainnya tampil biasa) */
@supports (animation-timeline:view()){
.cond,.feat,.step,.mcard,.stat,.mt,details.faq,.maker,.cta,.card,.sec>h2,.sec>.kick,.sec>p.lead,.tw,.bestline,details.dd{animation:reveal linear backwards;animation-timeline:view();animation-range:entry 0% entry 60%}
.grid3>:nth-child(3n+2),.steps>:nth-child(3n+2),.stats>:nth-child(4n+2){animation-range:entry 8% entry 68%}
.grid3>:nth-child(3n),.steps>:nth-child(3n),.stats>:nth-child(4n+3){animation-range:entry 16% entry 76%}
.stats>:nth-child(4n){animation-range:entry 24% entry 84%}
.maker .mph img{animation:reveal linear backwards;animation-timeline:view();animation-range:entry 10% entry 70%}
}
@keyframes reveal{from{opacity:0;transform:translateY(40px) scale(.97)}}
@supports (animation-timeline:scroll()){
.topnav .wrap{animation:navs linear both;animation-timeline:--pg;animation-range:0 160px}
.stApp{timeline-scope:--pg}[data-testid="stMain"]{scroll-timeline:--pg block}
}
@keyframes navs{to{height:56px;background:rgba(255,255,255,.99);box-shadow:0 1px 0 rgba(255,255,255,.9) inset,0 14px 30px -14px rgba(4,12,48,.6),0 0 0 1px rgba(8,20,55,.08)}}
@media(max-width:900px){.topnav .wrap{animation:none}.scan{display:none}}
/* ======== FIX NAVBAR MENTOK ======== */
div[data-testid="stElementContainer"]:has(style):not(:has(.topnav)),
div.element-container:has(style):not(:has(.topnav)){display:none!important}
.topnav{top:28px}
.topnav .wrap{width:calc(100% - 48px)}
@media(max-width:900px){
.topnav{top:14px}
.topnav .wrap{width:calc(100% - 24px)}
}
/* ======== RESPONSIF V3 ======== */
.stats{grid-template-columns:repeat(4,minmax(0,1fr))}
.stat>div:last-child{min-width:0}
@media(max-width:900px){
div[data-testid="stMainBlockContainer"]{padding-top:128px!important;padding-left:1rem!important;padding-right:1rem!important}
.wrap{padding:0 1rem}
.topnav .wrap{display:grid;grid-template-columns:1fr auto;gap:8px;padding:10px;border-radius:22px}
.topnav .logo{font-size:1.3rem;padding-left:6px}.topnav .logo svg{width:28px}
.navcta{padding:9px 16px;font-size:.85rem}
.links{grid-column:1/-1;order:3;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px;width:100%;overflow:visible}
.links a,.links a.on{text-align:center;padding:9px 2px;font-size:.85rem}
.hero,.phead{margin-top:-128px}.hero{padding-top:156px}.phead{padding-top:156px}
.stats{grid-template-columns:repeat(2,minmax(0,1fr))}
.stat b{white-space:normal}.stat span{display:block;line-height:1.35}
}
@media(min-width:601px) and (max-width:900px){
.grid3,.grid2,.steps,.g2m{grid-template-columns:repeat(2,minmax(0,1fr))!important}
.steps>:last-child{grid-column:1/-1}
.herocta .btn{flex:1 1 0}
}
@media(max-width:480px){
.stat{flex-direction:column;text-align:center;gap:8px}
.hero h1{font-size:2.4rem}
.pills{gap:8px;margin:22px 0}.pill{font-size:.78rem;padding:8px 12px}
.tile{height:136px;box-sizing:border-box;padding-top:30px}.tile.ill svg{width:56px}.tile .pc{transform-box:view-box}
.collage{gap:8px}
}
/* ======== ANIMASI SCROLL (diaktifkan oleh skrip) ======== */
.st-key-fx{position:absolute!important;width:0!important;height:0!important;overflow:hidden}
html.gl-js :is(.cond,.feat,.step,.mcard,.stat,.mt,details.faq,details.dd,.maker,.maker .mph img,.cta,.card,.sec>h2,.sec>.kick,.sec>p.lead,.tw,.bestline){animation:none}
html.gl-js .gl-rv{opacity:0;translate:0 56px;scale:.94}
html.gl-js .gl-rv.gl-l{translate:-60px 0}html.gl-js .gl-rv.gl-r{translate:60px 0}
html.gl-js .gl-rv.gl-z{translate:0 30px;scale:.85}
html.gl-js .gl-rv.gl-in{opacity:1;translate:0 0;scale:1;transition:opacity .8s var(--ease),translate .9s var(--ease),scale .9s var(--ease);transition-delay:var(--gl-d,0s)}
#gl-bar{position:fixed;left:0;top:0;height:4px;width:100%;transform-origin:0 50%;transform:scaleX(0);background:linear-gradient(90deg,#3569FF,#22D3EE,#C9A961);z-index:1000000;pointer-events:none}
@media(max-width:900px){html.gl-js .gl-rv.gl-l,html.gl-js .gl-rv.gl-r{translate:0 44px}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ animasi saat scroll
ANIM_JS = r'''
(function(){
  if (window.__gl) return; window.__gl = true;
  if (matchMedia('(prefers-reduced-motion: reduce)').matches || !('IntersectionObserver' in window)) return;
  var d = document, root = d.documentElement;
  root.classList.add('gl-js');
  var bar = d.createElement('div'); bar.id = 'gl-bar'; d.body.appendChild(bar);
  var SEL = '.sec>.kick,.sec>h2,.sec>p.lead,.cond,.feat,.step,.mcard,.stat,.mt,details.faq,details.dd,.maker,.cta,.card,.tw,.bestline,.seeall,.fg>div';

  function count(el){
    var b = el.querySelector('b'); if (!b || !/^\d+$/.test(b.textContent)) return;
    var end = +b.textContent, t0 = null;
    requestAnimationFrame(function f(t){
      if (t0 === null) t0 = t;
      var k = Math.min(1, (t - t0) / 1200);
      b.textContent = Math.round(end * k);
      if (k < 1) requestAnimationFrame(f);
    });
  }
  var io = new IntersectionObserver(function(list){
    list.forEach(function(e){
      if (!e.isIntersecting) return;
      var el = e.target; io.unobserve(el); el.classList.add('gl-in');
      if (el.classList.contains('stat')) count(el);
      var wait = 1100 + parseFloat(el.style.getPropertyValue('--gl-d') || 0) * 1000;
      setTimeout(function(){ el.classList.remove('gl-rv','gl-in','gl-l','gl-r','gl-z'); el.style.removeProperty('--gl-d'); }, wait);
    });
  }, {threshold: 0.08, rootMargin: '0px 0px -6% 0px'});

  function scan(){
    d.querySelectorAll(SEL).forEach(function(el){
      if (el.dataset.gl) return; el.dataset.gl = '1';
      var i = Array.prototype.indexOf.call(el.parentNode.children, el);
      el.classList.add('gl-rv');
      if (el.matches('.mcard')) el.classList.add(i % 2 ? 'gl-r' : 'gl-l');
      if (el.matches('.maker,.cta,.stat')) el.classList.add('gl-z');
      if (el.matches('.cond,.feat,.step,.stat,.mt,.fg>div')) el.style.setProperty('--gl-d', (i % 4) * 0.12 + 's');
      io.observe(el);
    });
  }

  var busy = false;
  function onScroll(){
    if (busy) return; busy = true;
    requestAnimationFrame(function(){
      busy = false;
      var m = d.querySelector('[data-testid="stMain"]'); if (!m) return;
      var y = m.scrollTop, max = m.scrollHeight - m.clientHeight;
      bar.style.transform = 'scaleX(' + (max > 0 ? y / max : 0) + ')';
      var c = d.querySelector('.collage');
      if (c) c.style.translate = innerWidth > 900 && y < 900 ? '0 ' + (y * 0.12) + 'px' : '';
    });
  }
  d.addEventListener('scroll', onScroll, true);
  new MutationObserver(scan).observe(d.body, {childList: true, subtree: true});
  scan(); onScroll();
})();
'''


def animate():
    loader = ("<script>const d=window.parent.document;if(!d.getElementById('gl-anim')){const s=d.createElement('script');"
              "s.id='gl-anim';s.textContent=" + json.dumps(ANIM_JS) + ";d.body.appendChild(s);}</script>")
    with st.container(key="fx"):
        components.html(loader, height=0)


# ------------------------------------------------------------------ routing + navbar
ROUTES = {"beranda": "Beranda", "periksa": "Periksa", "penyakit": "Penyakit", "tentang": "Tentang"}
page = st.query_params.get("p", "beranda")
page = page if page in ROUTES else "beranda"
S.setdefault("history", [])


def navbar(active: str) -> str:
    links = "".join(f'<a href="?p={k}" target="_self" class="{"on" if k == active else ""}">{v}</a>' for k, v in ROUTES.items())
    return (f'<div class="topnav"><div class="wrap"><a href="?p=beranda" target="_self">{logo()}</a><div class="links">{links}</div>'
            f'<a class="navcta" href="https://www.google.com/maps/search/dokter+gigi+terdekat" target="_blank" rel="noopener">{ic("pin", 19)}Cari Dokter Gigi</a></div></div>')


def page_head(k, title, sub, active) -> str:
    return f'{navbar(active)}<div class="full phead"><div class="wrap"><span class="kick">{esc(k)}</span><h1>{esc(title)}</h1><p>{esc(sub)}</p></div></div>'


def fab() -> str:
    return f'<a class="fab" href="?p=periksa" target="_self" title="Periksa sekarang" style="color:#fff">{ic("cam", 28)}</a>'


def footer() -> str:
    return f'''<div class="full foot"><div class="wrap"><div class="fg">
      <div>{logo(True)}<p>Pemeriksa awal kondisi gigi dan mulut dari foto intraoral dengan deep learning dan penjelasan Grad-CAM. Alat edukasi, bukan pengganti dokter gigi.</p></div>
      <div><h5>Navigasi</h5>{"".join(f'<a href="?p={k}" target="_self">{v}</a>' for k, v in ROUTES.items())}</div>
      <div><h5>Kondisi</h5>{"".join(f'<a href="?p=penyakit" target="_self">{esc(d["tag"])}</a>' for d in KB.values())}</div>
      <div><h5>Proyek</h5><p style="margin-top:0">Ujian Akhir Machine Learning 2026<br>{OWNER}<br>NIM {NIM}<br>{INSTITUTION}</p><a href="{DATASET_URL}" target="_blank">Sumber dataset ↗</a></div></div>
      <div class="fwm" aria-hidden="true">GigiLens</div><div class="fb"><span>© {datetime.now().year} {OWNER}. Hak cipta dilindungi.</span><span>Hasil bukan diagnosis medis. Konsultasikan ke dokter gigi.</span></div></div></div>{fab()}'''


def cond_card(k: str, d: dict, photos: dict) -> str:
    ph = photos.get(k)
    im = (f'<div class="im" style="background-image:url({ph});--c:{d["color"]}"><span class="tg">{esc(d["tag"])}</span></div>' if ph
          else f'<div class="im ill" style="--c:{d["color"]}"><span class="tg">{esc(d["tag"])}</span>{tooth_svg(d["color"], 92, plain=True)}</div>')
    return (f'<a class="cond" href="?p=penyakit" target="_self" style="--c:{d["color"]}">{im}<div class="bd"><h3>{esc(d["name"])}</h3>'
            f'<p>{esc(d["signs"][0])}. {esc(d["signs"][1])}.</p><span class="more">Pelajari {ic("arrow", 16)}</span></div></a>')


# ================================================================== halaman
def page_home():
    MARQUEE = ''.join(f'<span><i style="background:{d["color"]}"></i>{esc(d["name"])}</span>' for d in KB.values())
    photos = sample_photos()
    order = [k for k in KB if k in photos][:4]
    tiles = []
    if True:                                                  # hero memakai ilustrasi, bukan foto klinis
        spec = [("#2F6BFF", "#0B2E8A", "Foto intraoral", tooth_svg("#2F6BFF", 80, plain=True)),
                ("#F59E0B", "#E5484D", "Peta Grad-CAM", '<svg width="120" height="120" viewBox="0 0 120 120"><circle class="pc p1" cx="60" cy="60" r="50" fill="#E5484D" opacity=".55"/><circle class="pc p2" cx="60" cy="60" r="32" fill="#F59E0B" opacity=".75"/><circle class="pc p3" cx="60" cy="60" r="14" fill="#FDE68A"/></svg>'),
                ("#12A36B", "#0B7B55", "2 model AI", tooth_svg("#12A36B", 80, plain=True)),
                ("#8E5BD1", "#5B33A8", "Saran perawatan", tooth_svg("#8E5BD1", 80, plain=True))]
        SCAN = '<span class="scan"></span>'
        tiles = [f'<div class="tile ill" style="--c1:{a};--c2:{b}">{svg}<span class="cap">{esc(t)}</span>{SCAN if i == 0 else ""}</div>' for i, (a, b, t, svg) in enumerate(spec)]
    acc = best_accuracy()
    _ai, _, _ad = (acc or '').rstrip('%').partition('.')
    acc_html = (f'<b class="cnt" style="--t:{_ai}">{("." + _ad) if _ad else ""}%</b>' if acc else '')
    rate = (f'<div class="rate"><div class="rico">{ic("target", 26)}</div><div>{acc_html}<span>akurasi terbaik pada data uji</span></div></div>' if acc
            else f'<div class="rate"><div class="rico">{ic("target", 26)}</div><div><b>2 model</b><span>dibandingkan + Grad-CAM</span></div></div>')
    n_models = len(list(MODEL_DIR.glob("*_best.pt"))) if MODEL_DIR else 2
    st.markdown(f'''{navbar("beranda")}
    <div class="full hero"><div class="gridbg"></div><div class="wrap"><div class="hgrid"><div>
      <span class="eyebrow"><i></i>Deep learning · Grad-CAM · 6 kondisi</span>
      <h1>Periksa Gigi Lewat <em>Satu Foto</em></h1>
      <p class="sub">Pemeriksa awal kondisi gigi dan mulut berbasis AI.<br><b>2 model deep learning</b> | <b>6 kondisi</b> dikenali, lengkap dengan <b>penjelasan visual</b>.</p>
      <div class="pills"><span class="pill"><i>{ic("check", 12, 3)}</i>Gratis, tanpa daftar</span><span class="pill"><i>{ic("check", 12, 3)}</i>Hasil &lt; 1 menit</span><span class="pill"><i>{ic("check", 12, 3)}</i>Foto tidak disimpan</span></div>
      <div class="herocta"><a class="btn w" href="?p=periksa" target="_self">{ic("cam", 20)}Mulai Periksa</a><a class="btn o" href="?p=penyakit" target="_self">Pelajari Penyakit</a></div>
      <div class="byline">{avatar(44, 14)}<span>Dibuat oleh <b>{OWNER}</b></span></div></div>
      <div class="collage">{"".join(tiles)}<div class="flt"><i></i>Grad-CAM aktif</div>{rate}</div></div></div></div>
    <div class="stats"><div class="stat"><div class="sic">{tooth_svg("#2F6BFF", 26, plain=True)}</div><div><b>6</b><span>kondisi dikenali</span></div></div>
      <div class="stat"><div class="sic">{ic("cpu", 26)}</div><div><b>{n_models}</b><span>model deep learning</span></div></div>
      <div class="stat"><div class="sic">{ic("search", 26)}</div><div><b>Grad-CAM</b><span>penjelasan keputusan</span></div></div>
      <div class="stat"><div class="sic">{ic("bolt", 26)}</div><div><b>&lt; 1 menit</b><span>per pemeriksaan</span></div></div></div>
    <div class="marq" aria-hidden="true"><div class="mq">{MARQUEE}{MARQUEE}</div></div>
    <div class="sec c"><span class="kick">Kondisi yang dikenali</span><h2>Enam masalah gigi dan mulut yang <em>umum</em></h2>
      <p class="lead">Model dilatih untuk membedakan kondisi berikut dari foto intraoral. Pilih salah satu untuk mengenal ciri dan perawatannya.</p></div>
    <div class="grid3 cgrid">{"".join(cond_card(k, d, photos) for k, d in KB.items())}</div>
    <div class="seeall"><a class="btn line" href="?p=penyakit" target="_self">Lihat semua penyakit {ic("arrow", 18)}</a></div>
    <div class="full dark"><div class="wrap"><div class="sec c" style="padding:0"><span class="kick">Cara kerja</span><h2>Tiga langkah, kurang dari <em>satu menit</em></h2>
      <p class="lead">Dari foto sampai saran perawatan, semuanya jelas dan bisa dilihat alasannya.</p></div>
      <div class="steps"><div class="step"><div class="n">1</div><h3>Foto bagian mulut</h3><p>Cahaya cukup, fokus pada gigi atau gusi yang dikeluhkan, jarak sekitar 5-10 cm.</p></div>
        <div class="step"><div class="n">2</div><h3>Dua model membaca</h3><p>MobileNetV2 dan EfficientNetB0 menebak kondisi secara terpisah, lalu hasilnya dibandingkan.</p></div>
        <div class="step"><div class="n">3</div><h3>Lihat alasan dan saran</h3><p>Geser foto untuk melihat peta Grad-CAM, lalu baca ciri, perawatan, dan kapan ke dokter gigi.</p></div></div></div></div>
    <div class="sec c" style="padding-top:84px"><span class="kick">Teknologi</span><h2>Dua model, satu <em>tujuan</em></h2><p class="lead">Keduanya dilatih dengan cara yang sama agar perbandingannya adil.</p></div>
    <div class="grid2"><div class="mcard"><div class="big">01</div><span class="tagm">RINGAN · CEPAT</span><h3>MobileNetV2</h3><ul><li>Sekitar 2,2 juta parameter</li><li>Cocok untuk ponsel dan hosting gratis</li><li>Depthwise separable convolution</li></ul></div>
      <div class="mcard"><div class="big">02</div><span class="tagm">AKURAT · EFISIEN</span><h3>EfficientNetB0</h3><ul><li>Sekitar 4,0 juta parameter</li><li>Skala lebar, kedalaman, resolusi bersama</li><li>Blok squeeze-and-excitation</li></ul></div></div>
    <div class="sec c"><span class="kick">Mengapa GigiLens</span><h2>Dibuat agar bisa <em>dipercaya</em>, bukan sekadar menebak</h2></div>
    <div class="grid3"><div class="feat"><div class="fic">{ic("eye", 28)}</div><h3>Bisa dilihat alasannya</h3><p>Setiap hasil disertai peta Grad-CAM, sehingga Anda tahu bagian foto mana yang dipakai model.</p></div>
      <div class="feat"><div class="fic">{ic("layers", 28)}</div><h3>Dua model sebagai pembanding</h3><p>MobileNetV2 dan EfficientNetB0 menilai foto yang sama. Bila berbeda pendapat, Anda diberi tahu.</p></div>
      <div class="feat"><div class="fic">{ic("alert", 28)}</div><h3>Jujur saat tidak yakin</h3><p>Bila keyakinan di bawah 60%, hasilnya "Belum yakin", bukan tebakan yang dipaksakan.</p></div></div>
    <div class="sec"><div class="c" style="text-align:center"><span class="kick">FAQ</span><h2>Pertanyaan yang <em>sering</em> diajukan</h2></div><div style="max-width:820px;margin:30px auto 0">
      <details class="faq" open><summary>Apakah hasilnya diagnosis dokter?</summary><div class="a">Bukan. Ini perkiraan awal dari model dan hanya untuk edukasi. Diagnosis dan rencana perawatan tetap oleh dokter gigi.</div></details>
      <details class="faq"><summary>Foto seperti apa yang cocok?</summary><div class="a">Foto dari dalam mulut (intraoral) dengan cahaya terang, fokus, dan dekat. Foto selfie wajah atau foto gigi dari jauh tidak cocok.</div></details>
      <details class="faq"><summary>Apakah foto saya disimpan?</summary><div class="a">Aplikasi ini tidak menyimpan foto. Foto hanya diproses di memori selama sesi berjalan.</div></details>
      <details class="faq"><summary>Mengapa hasilnya "Belum yakin"?</summary><div class="a">Bila keyakinan model di bawah 60%, aplikasi tidak memaksa menebak. Foto ulang lebih dekat dan terang, atau periksakan ke dokter gigi.</div></details>
      <details class="faq"><summary>Apa itu Grad-CAM?</summary><div class="a">Peta panas yang menunjukkan bagian foto yang paling memengaruhi keputusan model. Bila area terang jatuh di luar bagian yang bermasalah, hasilnya perlu dicurigai.</div></details></div></div>
    {maker_section()}
    <div class="cta"><div><h2>Siap memeriksa <em>kondisi gigi</em> Anda?</h2><p>Unggah satu foto dan lihat hasilnya sekarang. Gratis dan tanpa daftar.</p></div><a class="btn w" href="?p=periksa" target="_self">{ic("cam", 20)}Periksa Sekarang</a></div>
    ''', unsafe_allow_html=True)


def best_arch(archs) -> str:
    """Model dengan F1 macro tertinggi pada data uji (dari tabel hasil training); bila tabel tidak ada, yang pertama."""
    try:
        t = pd.read_csv(TABLE_DIR / "perbandingan_model.csv", index_col=0)
        ok = [a for a in list(archs) + (["Ensemble"] if len(archs) > 1 else []) if a in t.index]
        return max(ok, key=lambda a: t.loc[a, "f1_macro"]) if ok else archs[0]
    except Exception:
        return archs[0]


def tips_html():
    tips = [("Cahaya terang dan merata", "Gunakan senter ponsel atau dekat jendela."), ("Dekat dan fokus", "Isi bingkai dengan gigi atau gusi bermasalah."),
            ("Bersihkan sisa makanan", "Kumur dulu agar tidak terbaca sebagai noda."), ("Satu keluhan per foto", "Foto terpisah untuk area berbeda.")]
    return "".join(f'<div class="tip"><i>{n}</i><div><b>{esc(a)}</b><br><span class="muted">{esc(b)}</span></div></div>' for n, (a, b) in enumerate(tips, 1))


def compare_slider(orig_arr, cam_arr, height=400):
    a, b = uri(orig_arr), uri(cam_arr)
    components.html(f'''<style>body{{margin:0;font-family:Inter,sans-serif}}#c{{position:relative;width:100%;max-width:{height}px;aspect-ratio:1/1;margin:0 auto;border-radius:26px;overflow:hidden;
    user-select:none;touch-action:none;box-shadow:0 20px 50px rgba(10,31,102,.25);cursor:ew-resize;background:#000}}#c img{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;pointer-events:none}}
    #t{{clip-path:inset(0 50% 0 0)}}#h{{position:absolute;top:0;bottom:0;left:50%;width:3px;background:#2F6BFF;transform:translateX(-50%)}}
    #k{{position:absolute;top:50%;left:50%;width:46px;height:46px;border-radius:50%;background:#2F6BFF;transform:translate(-50%,-50%);color:#fff;display:grid;place-items:center;font-size:20px;box-shadow:0 6px 20px rgba(0,0,0,.35);border:3px solid #fff}}
    .l{{position:absolute;bottom:14px;background:rgba(10,31,102,.85);color:#fff;font-weight:700;font-size:12px;letter-spacing:.08em;padding:7px 14px;border-radius:99px}}</style>
    <div id="c"><img src="{b}"><img id="t" src="{a}"><span class="l" style="left:14px">FOTO</span><span class="l" style="right:14px">GRAD-CAM</span><div id="h"><div id="k">↔</div></div></div>
    <script>const c=document.getElementById('c'),t=document.getElementById('t'),h=document.getElementById('h');let d=false;
    function mv(x){{const r=c.getBoundingClientRect();let p=Math.min(1,Math.max(0,(x-r.left)/r.width))*100;t.style.clipPath='inset(0 '+(100-p)+'% 0 0)';h.style.left=p+'%'}}
    c.addEventListener('pointerdown',e=>{{d=true;c.setPointerCapture(e.pointerId);mv(e.clientX)}});c.addEventListener('pointermove',e=>{{if(d)mv(e.clientX)}});
    c.addEventListener('pointerup',()=>d=false);</script>''', height=height + 4)


def build_report(name, main, d, conf, sure, agree, img, alpha):
    orig = uri(np.asarray(img.resize((480, int(480 * img.height / img.width)))))
    cam = uri(overlay(main["base"], main["cam"], alpha))
    rows = "".join(f"<tr><td>{esc(kb(n)['name'])}</td><td>{p * 100:.1f}%</td></tr>" for n, p in sorted(zip(main["names"], main["probs"]), key=lambda x: -x[1]))
    return f'''<!doctype html><meta charset="utf-8"><title>Laporan GigiLens</title>
<body style="font-family:system-ui;max-width:760px;margin:30px auto;color:#0E1B3D;padding:0 16px">
<h1>🦷 Laporan GigiLens</h1><p>{datetime.now():%d %B %Y %H:%M} · berkas: {esc(name)} · model: {esc(main["arch"])}</p>
<h2>{esc(d["name"]) if sure else "Belum yakin"} ({conf * 100:.1f}%)</h2><p>{"Kedua model sepakat." if agree else "Model berbeda pendapat."}</p>
<div style="display:flex;gap:12px"><img src="{orig}" style="width:48%"><img src="{cam}" style="width:48%"></div>
<table border="1" cellpadding="6" style="border-collapse:collapse;margin-top:14px"><tr><th>Kelas</th><th>Probabilitas</th></tr>{rows}</table>
<p><b>Saran:</b> {esc(d["doctor"])}</p><p style="color:#5B6B8C;font-size:.85rem">Alat edukasi hasil proyek kuliah, bukan diagnosis medis. Konsultasikan ke dokter gigi.</p></body>'''


def page_check():
    st.markdown(page_head("Periksa", "Unggah foto intraoral", "Hasil hanya perkiraan awal dari model, bukan diagnosis.", "periksa"), unsafe_allow_html=True)
    with st.container(key="sheet"):
        if MODEL_DIR is None:
            st.error("File model `*_best.pt` tidak ditemukan. Jalankan notebook dulu, lalu taruh folder `models` di sebelah app.py atau atur MODEL_DIR.")
            return
        archs = [p.name.replace("_best.pt", "") for p in sorted(MODEL_DIR.glob("*_best.pt"))]
        step_ph = st.empty()
        left, right = st.columns([1.3, 1], gap="large")
        with left:
            with st.container(key="upcard"):
                src = st.radio("Sumber", ["Unggah file", "Kamera"], horizontal=True, label_visibility="collapsed", key="src")
                up = (st.file_uploader("Seret foto ke sini atau pilih file (JPG/PNG, maks 10 MB)", type=["jpg", "jpeg", "png", "webp"])
                      if src == "Unggah file" else st.camera_input("Ambil foto"))
                photos = sample_photos()
                if photos and src == "Unggah file":
                    st.markdown('<div class="demo">Tidak punya foto? Coba foto contoh dari dataset:</div>', unsafe_allow_html=True)
                    keys = list(photos)
                    for i in range(0, len(keys), 3):
                        for c, k in zip(st.columns(3), keys[i:i + 3]):
                            c.button(KB.get(k, {}).get("tag", k), key=f"demo_{k}", on_click=lambda k=k: S.__setitem__("demo", k), **FULL)
                with st.expander("Pengaturan"):
                    main_arch = st.selectbox("Model utama (untuk Grad-CAM dan ringkasan)", archs + (["Ensemble"] if len(archs) > 1 else []),
                                             index=(archs + ["Ensemble"]).index(best_arch(archs)))
                    alpha = st.slider("Kekuatan Grad-CAM", 0.2, 0.9, 0.6, 0.05)
        with right:
            st.markdown(f'<div class="card"><h4>Tips foto yang baik</h4>{tips_html()}</div>', unsafe_allow_html=True)
        photos = sample_photos()
        if up is not None:
            data, fname = up.getvalue(), getattr(up, "name", None) or "kamera.jpg"
        elif S.get("demo") in photos:
            data, fname = base64.b64decode(photos[S["demo"]].split(",", 1)[1]), f"contoh_{S['demo']}.jpg"
            st.info(f"Memakai foto contoh: {KB.get(S['demo'], {}).get('tag', S['demo'])}. Unggah foto Anda sendiri untuk mengganti.")
        else:
            step_ph.markdown(stepper(1), unsafe_allow_html=True)
            st.markdown('<div class="card" style="margin-top:22px;text-align:center;height:auto;padding:46px 26px"><h4>Belum ada foto</h4><p>Unggah foto intraoral di atas untuk memulai. Hasil dan penjelasan visual akan muncul di sini.</p></div>', unsafe_allow_html=True)
            return
        step_ph.markdown(stepper(2), unsafe_allow_html=True)
        if not data or len(data) > MAX_MB * 1024 * 1024:
            st.error(f"Berkas kosong atau lebih dari {MAX_MB} MB."); return
        try:
            img = to_rgb(data)
        except (UnidentifiedImageError, OSError):
            st.error("File bukan gambar yang valid."); return

        with st.spinner("Memeriksa foto…"):
            res = {a: run_model(a, img, cam=True) for a in archs}
        allres = dict(res)
        if len(res) > 1:                                       # ensemble = rata-rata probabilitas (sama dengan notebook); Grad-CAM = rata-rata peta kedua model
            rs = list(res.values())
            cam_e = np.mean([r["cam"] for r in rs], axis=0)
            allres["Ensemble"] = dict(arch="Ensemble", names=rs[0]["names"], probs=np.mean([r["probs"] for r in rs], axis=0), base=rs[0]["base"],
                                      ms=sum(r["ms"] for r in rs), cam=cam_e / (cam_e.max() + 1e-8))
        main = allres[main_arch]
        names, probs = main["names"], main["probs"]
        top = int(probs.argmax()); d = kb(names[top]); conf = float(probs[top])
        agree = len({int(r["probs"].argmax()) for r in res.values()}) == 1
        sure = conf >= CONF_MIN
        color = d["color"] if sure else "#8A97B5"
        S["history"].insert(0, dict(waktu=datetime.now().strftime("%H:%M:%S"), berkas=fname, hasil=d["name"] if sure else "Belum yakin",
                                    keyakinan=f"{conf * 100:.1f}%", model=main_arch))
        S["history"] = S["history"][:30]

        step_ph.markdown(stepper(4), unsafe_allow_html=True)
        sig = (len(data), main_arch)
        if S.get("sig") != sig:
            S["sig"] = sig
            st.toast("Analisis selesai", icon="✅")
        st.markdown('<div class="sec" style="padding:40px 0 22px"><span class="kick">Hasil pemeriksaan</span></div>', unsafe_allow_html=True)
        a, b = st.columns([1, 1], gap="large", vertical_alignment="center")
        with a:
            with st.container(key="slidebox"):
                compare_slider(main["base"], overlay(main["base"], main["cam"], alpha))
                st.caption("Geser garis biru untuk membandingkan foto dengan Grad-CAM (merah/kuning = area yang paling memengaruhi model).")
        with b:
            st.markdown(f'''<div class="res" style="--c:{color}"><div class="top">{ring(conf, color)}<div><div class="l">Perkiraan kondisi</div>
              <h2>{esc(d["name"]) if sure else "Belum yakin"}</h2><span class="badge">{"Keyakinan memadai" if sure else "Keyakinan rendah"}</span></div></div>
              <p style="margin-top:16px">{esc(d["what"]) if sure else "Model kurang yakin. Foto ulang lebih dekat dengan cahaya terang, atau periksa ke dokter gigi."}</p>
              <div class="alert">{ic("alert", 20)}<span><b>Segera ke dokter</b> bila ada nyeri hebat, wajah atau gusi membengkak, demam, atau sulit menelan, tanpa menunggu hasil aplikasi.</span></div>
              <p style="margin:14px 0 0">{'<span class="ok">✓ Kedua model sepakat</span>' if agree else '<span class="no">✕ Kedua model berbeda pendapat, hati-hati</span>'}</p></div>''', unsafe_allow_html=True)
            if sure and conf < 0.8:
                st.markdown('<div class="warnbox">Keyakinan sedang. Anggap hasil ini sebagai petunjuk, bukan kepastian.</div>', unsafe_allow_html=True)
        st.write("")
        t1, t2, t3 = st.tabs(["Probabilitas", "Saran perawatan", "Laporan"])
        with t1:
            label = main_arch + (" · terbaik" if main_arch == best_arch(archs) else "")
            c1, c2 = st.columns([1.2, 1], gap="large")
            c1.markdown(f'<div class="card" style="height:auto"><h4>Semua kelas · {esc(label)}</h4><br>{bars(names, probs)}</div>',
                        unsafe_allow_html=True)
            kedua = int(np.argsort(-probs)[1])
            selisih = (probs[top] - probs[kedua]) * 100
            rows = "".join(
                f'<tr><td>{esc(r["arch"])}</td><td>{esc(kb(r["names"][int(r["probs"].argmax())])["name"])}</td>'
                f'<td>{r["probs"].max() * 100:.1f}%</td></tr>' for r in allres.values())
            c2.markdown(
                f'<div class="card" style="height:auto"><h4>Ringkasan</h4>'
                f'<p>Tebakan teratas <b>{esc(kb(names[top])["name"])}</b> ({conf * 100:.1f}%). '
                f'Urutan kedua {esc(kb(names[kedua])["name"])} ({probs[kedua] * 100:.1f}%), '
                f'selisih {selisih:.1f} poin.</p>'
                f'<div class="doc">{"Keyakinan memenuhi batas 60%." if sure else "Keyakinan di bawah 60%, jadi hasil dianggap belum yakin."}</div>'
                f'<br><h4>Perbandingan model</h4>'
                f'<table class="cmp"><tr><th>Model</th><th>Prediksi</th><th>Yakin</th></tr>{rows}</table></div>',
                unsafe_allow_html=True)
        with t2:
            if not sure:
                st.info("Karena model belum yakin, tidak ada saran khusus. Periksakan ke dokter gigi bila ada keluhan.")
            else:
                c1, c2 = st.columns(2, gap="large")
                c1.markdown(f'<div class="card"><h4>Ciri yang sering tampak</h4><ul class="cl">{lis(d["signs"])}</ul><br><h4>Penyebab umum</h4>{chips(d["causes"])}</div>', unsafe_allow_html=True)
                c2.markdown(f'<div class="card"><h4>Perawatan awal</h4><ul class="cl">{lis(d["care"])}</ul><div class="doc"><b>Kapan ke dokter gigi</b><br>{esc(d["doctor"])}</div></div>', unsafe_allow_html=True)
        with t3:
            st.download_button("Unduh laporan (HTML)", build_report(fname, main, d, conf, sure, agree, img, alpha),
                               file_name="laporan_gigilens.html", mime="text/html")
            if S["history"]:
                st.markdown("**Riwayat pemeriksaan sesi ini**")
                st.dataframe(pd.DataFrame(S["history"]), hide_index=True, **FULL)


def page_diseases():
    st.markdown(page_head("Penyakit", "Kenali kondisinya", "Informasi umum untuk edukasi. Diagnosis tetap oleh dokter gigi.", "penyakit"), unsafe_allow_html=True)
    with st.container(key="sheet"):
        st.markdown("".join(
            f'''<details class="dd" style="--c:{d["color"]}"{" open" if i == 0 else ""}><summary>{tooth_svg(d["color"], 46)}<div><b>{esc(d["name"])}</b><small>{esc(d["what"])}</small></div></summary>
            <div class="in"><div><h4>Ciri</h4><ul class="cl">{lis(d["signs"])}</ul></div><div><h4>Perawatan awal</h4><ul class="cl">{lis(d["care"])}</ul></div>
            <div><h4>Penyebab umum</h4>{chips(d["causes"])}<div class="doc"><b>Kapan ke dokter gigi</b><br>{esc(d["doctor"])}</div></div></div></details>'''
            for i, d in enumerate(KB.values())), unsafe_allow_html=True)


def results_html(cmp_: pd.DataFrame, eff: pd.DataFrame | None) -> str:
    cols = [(k, n) for k, n in [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced acc."), ("f1_macro", "F1 macro"),
                                ("roc_auc_ovr_macro", "ROC-AUC"), ("kappa", "Kappa")] if k in cmp_.columns]
    base = [i for i in cmp_.index if i != "Ensemble"] or list(cmp_.index)
    key = "f1_macro" if "f1_macro" in cmp_.columns else cols[0][0]
    best = max(cmp_.index, key=lambda i: cmp_.loc[i, key])      # Ensemble ikut dinilai
    cards = "".join(f'<div class="mt"><span>{n}</span><b>{cmp_.loc[best, k] * 100:.1f}%</b></div>' if k == "accuracy" else
                    f'<div class="mt"><span>{n}</span><b>{cmp_.loc[best, k]:.3f}</b></div>' for k, n in cols if k in ("accuracy", "f1_macro", "roc_auc_ovr_macro", "kappa"))
    top = {k: cmp_[k].idxmax() for k, _ in cols}
    head = "".join(f"<th>{n}</th>" for _, n in cols)
    body = "".join(f'<tr><td class="mn">{esc(i)}{"<em>terbaik</em>" if i == best else ""}</td>' +
                   "".join(f'<td class="{"top" if top[k] == i else ""}">{cmp_.loc[i, k]:.4f}</td>' for k, _ in cols) + "</tr>" for i in cmp_.index)
    out = (f'<div class="bestline"><span class="kick">Model terbaik</span><h3>{esc(best)}</h3></div><div class="mgrid">{cards}</div>'
           f'<div class="tw"><table class="rt"><tr><th>Model</th>{head}</tr>{body}</table></div>')
    if eff is not None and len(eff):
        names = {"parameter_total": "Parameter", "ukuran_file_MB": "Ukuran (MB)", "latensi_ms_per_gambar": "Latensi (ms)", "waktu_training_menit": "Training (menit)"}
        ec = [c for c in names if c in eff.columns]
        fmt = {"parameter_total": lambda v: f"{int(v):,}".replace(",", "."), "ukuran_file_MB": lambda v: f"{v:.2f}",
               "latensi_ms_per_gambar": lambda v: f"{v:.1f}", "waktu_training_menit": lambda v: f"{v:.1f}"}
        low = {c: eff[c].idxmin() for c in ec}
        eb = "".join(f'<tr><td class="mn">{esc(i)}</td>' + "".join(f'<td class="{"top" if low[c] == i else ""}">{fmt[c](eff.loc[i, c])}</td>' for c in ec) + "</tr>" for i in eff.index)
        out += (f'<h4 class="subh">Efisiensi</h4><div class="tw"><table class="rt"><tr><th>Model</th>{"".join(f"<th>{names[c]}</th>" for c in ec)}</tr>{eb}</table></div>'
                '<p class="muted" style="margin-top:10px">Sel yang ditebalkan hijau menandakan nilai terbaik pada kolom itu (metrik: tertinggi, efisiensi: terendah).</p>')
    return out


def page_about():
    st.markdown(page_head("Tentang & Hasil", "Proyek, model, dan hasil", "Dibuat sebagai Ujian Akhir Machine Learning 2026.", "tentang"), unsafe_allow_html=True)
    with st.container(key="sheet"):
        steps = [("Dataset", "Oral Diseases (Kaggle), data original saja"), ("Bersihkan", "Cek gambar rusak dan hapus duplikat"), ("Split", "70/15/15 sebelum augmentasi"),
                 ("Augmentasi", "Maks. rasio 1:4, hanya data latih"), ("Latih", "Transfer learning 2 fase dari ImageNet"), ("Jelaskan", "Grad-CAM pada tiap prediksi")]
        st.markdown('<div class="grid3 g2m" style="margin-top:0">' + "".join(
            f'<div class="card"><span class="kick">Langkah {i}</span><h4 style="margin-top:12px">{esc(a)}</h4><p>{esc(b)}</p></div>' for i, (a, b) in enumerate(steps, 1)) + '</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="grid2"><div class="card"><h4>Batasan</h4><p>Dilatih pada foto dataset publik, bukan data klinis. Foto ponsel dengan cahaya berbeda bisa menurunkan akurasi. Bukan alat diagnosis.</p></div>'
                    f'<div class="card"><h4>Sumber dataset</h4><p>Oral Diseases, Kaggle (salmansajid05). Cek lisensi pada halaman dataset.</p><a href="{DATASET_URL}" target="_blank" style="color:#2F6BFF;font-weight:700">Buka di Kaggle ↗</a></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="sec" style="padding-top:50px"><span class="kick">Hasil</span><h2>Perbandingan model pada data uji</h2></div>', unsafe_allow_html=True)
        shown = False
        if TABLE_DIR and (TABLE_DIR / "perbandingan_model.csv").exists():
            cmp_ = pd.read_csv(TABLE_DIR / "perbandingan_model.csv", index_col=0)
            keep = [c for c in ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc_ovr_macro", "kappa"] if c in cmp_.columns]
            eff_ = pd.read_csv(TABLE_DIR / "efisiensi_model.csv", index_col=0) if (TABLE_DIR / "efisiensi_model.csv").exists() else None
            st.markdown(results_html(cmp_, eff_), unsafe_allow_html=True)
            shown = True
            fig_dir = TABLE_DIR.parent / "figures"
            for p in [fig_dir / "10_perbandingan_model.png", *sorted(fig_dir.glob("*confusion*.png"))]:
                if p.exists():
                    st.image(str(p), **FULL)
        if not shown:
            st.info("Tabel hasil muncul otomatis bila folder `oral_output/tables` ada di sebelah folder model.")
        st.markdown(maker_section(), unsafe_allow_html=True)


{"beranda": page_home, "periksa": page_check, "penyakit": page_diseases, "tentang": page_about}[page]()

# footer dan tombol kamera tampil di SEMUA halaman (termasuk saat halaman berhenti lebih awal)
st.markdown(footer(), unsafe_allow_html=True)
animate()