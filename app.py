"""TomatoCare - website deteksi penyakit daun tomat (Streamlit + YOLO11)."""
import base64, hashlib, io, json, zipfile
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

import penyakit

DASAR = Path(__file__).resolve().parent
MODELS, FOTO = DASAR / "models", DASAR / "foto"
WARNA = {"tinggi": "#b83a22", "sedang": "#a86b0c", "sehat": "#1d7a48"}
MAKS_FOTO = 30

# Penyaring "bukan daun tomat"
MIN_DAUN = 0.10    # porsi minimal piksel berwarna daun (hijau/kuning/cokelat) pada foto
MIN_UTAMA = 0.45   # keyakinan minimal deteksi teratas agar hasil ditampilkan

st.set_page_config(page_title="TomatoCare | Diagnosa Daun Tomat",
                   page_icon=Image.open(FOTO / "logo_tomat.png"), layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
.stApp :is(p,li,span,div,label,a,button,input,textarea,h1,h2,h3,h4,h5,h6,td,th){
  font-family:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}
[data-testid="stIconMaterial"],.stApp [class*="material-symbols"]{font-family:'Material Symbols Rounded'!important}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{font-weight:800;letter-spacing:-.02em;color:#17301f}
.stApp h2{font-size:1.5rem;margin-top:.2rem}
.block-container{max-width:1120px;padding-top:2.4rem;padding-bottom:3rem}
[data-testid="stLogo"]{height:2.4rem;max-width:14rem}

/* sidebar */
[data-testid="stSidebar"]{background:#fbf8ef;border-right:1px solid #e3dcc7}
[data-testid="stSidebarNavLink"]{border-radius:999px;font-weight:600;padding:.45rem .9rem}
[data-testid="stSidebarNavLink"][aria-current="page"]{background:#234d37}
[data-testid="stSidebarNavLink"][aria-current="page"] span{color:#fff}

/* tombol pill */
.stApp [data-testid^="stBaseButton"]{border-radius:999px;font-weight:600}
.stApp [data-testid="stBaseButton-primary"]{background:#234d37;border-color:#234d37;color:#fff}
[data-testid="stFileUploaderDropzone"]{background:#fff;border:1.5px dashed #b6c4aa;border-radius:16px}

/* kartu putih membulat */
[class*="st-key-kt-"]{background:#fff;border:1px solid #e3dcc7;border-radius:18px}

/* banner hijau */
.banner{position:relative;background:linear-gradient(135deg,#1f4a36,#2f6247);border-radius:20px;padding:1.7rem 1.9rem;margin-bottom:1.5rem}
.banner .atas{color:#e9c96f;margin-bottom:.45rem}
.banner-judul{font-size:clamp(1.5rem,3.2vw,2.2rem);font-weight:800;letter-spacing:-.02em;line-height:1.15;color:#fff}
.banner p{color:rgba(255,255,255,.78);margin:.55rem 0 0;font-size:.95rem;max-width:40rem}
.banner::after{content:"";position:absolute;right:1.7rem;top:1.5rem;width:10px;height:10px;border-radius:50%;background:#e9c46a}

/* hero beranda */
.st-key-hero{background:linear-gradient(135deg,#1f4a36,#2f6247);border-radius:24px;padding:clamp(1.2rem,3vw,2.3rem)}
.st-key-hero .atas{color:#e9c96f}
.st-key-hero .judul-besar{color:#fff}
.st-key-hero .lead{color:rgba(255,255,255,.82)}
.st-key-hero [data-testid="stBaseButton-primary"]{background:#f3efe2;border-color:#f3efe2;color:#1f4a36}
.st-key-hero [data-testid="stBaseButton-secondary"]{background:transparent;border:1px solid rgba(255,255,255,.55);color:#fff}
.st-key-hero button p{color:inherit}

.atas{font-size:.72rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:#b83a22;margin-bottom:.5rem}
.judul-besar{font-size:clamp(1.9rem,4.2vw,2.8rem);line-height:1.14;font-weight:800;letter-spacing:-.025em;color:#17301f;margin:0 0 1rem}
.lead{font-size:1.04rem;line-height:1.7;color:#4c5850;max-width:34rem;margin-bottom:1.2rem}
.kolase{display:grid;grid-template-columns:1.4fr 1fr;grid-template-rows:1fr 1fr;gap:8px;height:clamp(240px,34vw,350px)}
.kolase img{width:100%;height:100%;object-fit:cover;border-radius:14px;min-height:0}
.kolase img:first-child{grid-row:span 2}
.jarak{height:1.6rem}

.grid-langkah{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem;margin-top:.8rem}
.langkah{background:#fff;border:1px solid #e3dcc7;border-radius:18px;padding:1.1rem 1.2rem}
.langkah .no{display:inline-flex;align-items:center;justify-content:center;width:2rem;height:2rem;border-radius:50%;background:#234d37;color:#fff;font-weight:800;font-size:.95rem}
.langkah h4{margin:.7rem 0 .25rem;padding:0;font-size:1.05rem}
.langkah p{color:#5b665f;font-size:.92rem;line-height:1.6;margin:0}

.grid-kartu{display:grid;grid-template-columns:repeat(auto-fill,minmax(172px,1fr));gap:1rem;margin-top:.8rem}
.kartu,.kartu:hover,.kartu:visited{text-decoration:none;color:inherit}
.kartu{display:block;border:1px solid #e3dcc7;border-radius:18px;overflow:hidden;background:#fff;transition:box-shadow .15s,transform .15s}
.kartu:hover{box-shadow:0 8px 20px rgba(35,77,55,.14);transform:translateY(-2px)}
.kartu .foto{border-radius:0}
.kartu-isi{padding:.65rem .85rem .85rem}
.kartu-nama{font-weight:700;font-size:.92rem;line-height:1.3;min-height:2.4em;color:#17301f}

.foto{width:100%;aspect-ratio:4/3;background-size:cover;background-position:center;border-radius:12px}
.nama{font-weight:800;font-size:1.05rem;margin:.6rem 0 0;color:#17301f}
.latin{font-style:italic;color:#6a746d;font-size:.88rem}
.label{display:inline-block;font-size:.68rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;border:1px solid currentColor;border-radius:999px;padding:1px 9px;margin:.35rem 0 0}
.diagnosa{border-left:4px solid var(--w);background:#f6f3e8;padding:.7rem 1rem;margin:.4rem 0 .8rem;border-radius:0 12px 12px 0}
.diagnosa b{color:var(--w);font-size:1.05rem}.diagnosa span{color:#5b665f;font-size:.9rem}

@media(max-width:700px){
  .block-container{padding-left:1rem;padding-right:1rem;padding-top:1.6rem}
  .grid-kartu{grid-template-columns:repeat(2,1fr);gap:.7rem}
  .banner{padding:1.3rem 1.2rem}
}


/* ===== tampilan TomatoCare ===== */
.stApp{background:#f6faf4}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{color:#24221f}
[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1400px;padding:1.5rem 1.8rem 2rem}
[data-testid="stSidebar"]{background:url("data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20viewBox%3D%270%200%20260%20100%27%20preserveAspectRatio%3D%27none%27%3E%3Cpath%20d%3D%27M0%200H220C130%2010%2045%2045%200%20100Z%27%20fill%3D%27%232e7d32%27/%3E%3C/svg%3E") left top/100% 100px no-repeat,url("data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20viewBox%3D%270%200%20260%20100%27%20preserveAspectRatio%3D%27none%27%3E%3Cpath%20d%3D%27M0%200C60%2055%20140%2085%20220%20100H0Z%27%20fill%3D%27%232e7d32%27/%3E%3C/svg%3E") left bottom/100% 70px no-repeat,#fbfdf9;border-right:1px solid #dde9da}
[data-testid="stSidebarUserContent"]{padding-bottom:5rem}
.merek{text-align:center;font-size:1.9rem;font-weight:800;color:#2b5a27;line-height:1.3}
.merek img{width:6rem;display:block;margin:0 auto}.merek b{color:#2e7d32}
.merek small{display:block;font-size:.95rem;font-weight:500;color:#333;line-height:1.4}
[data-testid="stSidebar"] a{border-radius:12px;padding:.75rem 1rem;width:100%}
[data-testid="stSidebar"] a *{color:#2a2a2a;font-weight:600}
[data-testid="stSidebar"] a [data-testid="stIconMaterial"]{color:#2e7d32;font-size:1.6rem}
.stApp [class*="st-key-aktif"] a{background:#2e7d32;box-shadow:0 5px 12px rgba(46,125,50,.3)}
.stApp [class*="st-key-aktif"] a *{color:#fff!important}
.info{background:#e6f2e3;border-radius:14px;padding:.9rem 1rem;font-size:.85rem;line-height:1.55;color:#444}
.info b{display:block;color:#2e7d32;font-size:.95rem;margin-bottom:.4rem}
.versi{text-align:center;font-size:.82rem;color:#555}
.stApp [data-testid="stBaseButton-primary"]{background:#2e7d32;border-color:#2e7d32;color:#fff}
.banner{background:#2e7d32}
.st-key-hero{position:relative;isolation:isolate;overflow:hidden;border-radius:22px;background:#eef2e4;min-height:410px;justify-content:center;padding:2rem 3.5rem;box-shadow:0 4px 14px rgba(0,0,0,.08)}
.st-key-hero [data-testid="stElementContainer"]:has(.foto-hero){position:absolute;top:0;right:0;bottom:0;width:60%;height:100%;z-index:-1}
.st-key-hero [data-testid="stElementContainer"]:has(.foto-hero) *{height:100%}
.foto-hero{background-size:cover;background-position:center;-webkit-mask-image:linear-gradient(90deg,transparent,#000 40%);mask-image:linear-gradient(90deg,transparent,#000 40%)}
.nama-hero{font-size:clamp(2.6rem,5.5vw,4.8rem);font-weight:800;line-height:1.1;color:#14380f}.nama-hero b{color:#2e7d32}
.sub-hero{font-size:clamp(1.2rem,2vw,1.7rem);font-weight:800;line-height:1.3;color:#2a2a2a;max-width:28rem;margin:.4rem 0 1rem}
.teks-hero{max-width:26rem;color:#333}
.st-key-hero button{padding:.7rem 2rem;min-height:3.3rem}
.judul-seksi{display:flex;align-items:center;gap:.7rem;font-size:1.5rem;font-weight:800;color:#24221f;margin:.8rem 0}
.judul-seksi img{width:2.6rem}.judul-seksi::after{content:"";flex:1;height:2px;background:#2e7d32}
.grid-langkah{grid-template-columns:repeat(4,1fr);gap:3rem;margin:0}
.langkah{position:relative;background:#e3f1e1;border:0;text-align:center;padding:1.2rem .8rem}
.langkah .no{position:absolute;top:.8rem;left:.8rem;background:#2e7d32}
.langkah img{width:3.4rem;height:3.4rem}
.langkah:not(:last-child)::after{content:"›";position:absolute;right:-2.1rem;top:50%;transform:translateY(-50%);font-size:3rem;color:#8fbf8a}
.grid-kartu{grid-template-columns:repeat(5,1fr);margin:0}
.kartu{position:relative;border:0;box-shadow:0 3px 10px rgba(0,0,0,.1)}
.kartu .foto{aspect-ratio:1;border-radius:0}
.kartu-nama{position:absolute;left:6px;right:6px;bottom:6px;min-height:0;background:#2e7d32;color:#fff;border-radius:999px;text-align:center;padding:.4rem .2rem;font-size:.8rem}
@media(max-width:1100px){.grid-langkah{grid-template-columns:repeat(2,1fr);gap:1rem}.langkah::after{display:none}.grid-kartu{grid-template-columns:repeat(3,1fr)}}
@media(max-width:700px){
  .block-container{padding:3.5rem 1rem 2rem}
  .st-key-hero{padding:1.4rem;min-height:0}
  .st-key-hero [data-testid="stElementContainer"]:has(.foto-hero){width:100%;opacity:.2}
  .grid-langkah{grid-template-columns:1fr}
  .grid-kartu{grid-template-columns:repeat(2,1fr)}
}

/* rapikan untuk layar laptop */
[data-testid="stSidebarHeader"]{height:2.2rem;min-height:0;margin-bottom:0}
.merek{font-size:1.55rem;margin-bottom:1.2rem}
.merek img{width:4.2rem}.merek small{font-size:.85rem}
[data-testid="stSidebar"] a{padding:.55rem .9rem}
[data-testid="stSidebar"] hr{margin:.5rem 0}
.info{font-size:.8rem}
.block-container{max-width:1200px;padding-top:2.8rem}
.st-key-hero{min-height:270px;padding:1.6rem 2.4rem}
.st-key-hero [data-testid="stElementContainer"]:has(.foto-hero){width:45%}
.nama-hero{font-size:clamp(2.4rem,4vw,3.4rem)}
.sub-hero{font-size:1.3rem;max-width:none;margin:.3rem 0 .6rem}
.teks-hero{margin-bottom:.6rem}
.st-key-hero button{min-height:2.8rem;padding:.4rem 1.6rem}
.judul-seksi{font-size:1.3rem;margin:.2rem 0}
.judul-seksi img{width:2.1rem}
.langkah{padding:.8rem .6rem}
.langkah img{width:2.4rem;height:2.4rem}
.langkah h4{font-size:.95rem;margin-top:.4rem}
.langkah p{font-size:.8rem;line-height:1.45}
.grid-kartu{gap:.8rem}
.kartu .foto{aspect-ratio:4/3}
@media(max-width:700px){
  .block-container{padding-top:3.5rem}
  .st-key-hero{padding:1.2rem}
  .st-key-hero [data-testid="stElementContainer"]:has(.foto-hero){width:100%}
}

/* halaman periksa daun */
.banner{padding:1.1rem 1.6rem;margin-bottom:.4rem;border-radius:16px}
.banner .atas,.banner::after{display:none}
.banner-judul{font-size:1.7rem}
.banner p{margin-top:.2rem}
[data-testid="stMetric"]{background:#e3f1e1;border-radius:14px;padding:.6rem 1rem}
[data-testid="stMetricValue"]{font-size:1.7rem}
.diagnosa{margin-top:0}

/* beranda lebih lega */
.st-key-hero{background:#eaf3e6;box-shadow:none;min-height:300px;padding:2rem 2.6rem}
.st-key-hero [data-testid="stElementContainer"]:has(.foto-hero){top:50%;bottom:auto;right:3rem;width:250px;height:250px;transform:translateY(-50%);z-index:0}
.foto-hero{-webkit-mask-image:none;mask-image:none;border-radius:50%;border:8px solid #fff}
.st-key-hero [data-testid="stElementContainer"]:not(:has(.foto-hero)){max-width:62%}
.judul-seksi{margin:1.8rem 0 .8rem;font-size:1.2rem}
.judul-seksi::after{background:#dde9da;height:1px}
.grid-langkah{gap:1.5rem}
.langkah{background:transparent;text-align:left;padding:0;border-radius:0}
.langkah::after{display:none}
.langkah img{display:none}
.langkah .no{position:static;width:1.8rem;height:1.8rem}
.grid-kartu.ringkas{grid-template-columns:repeat(4,1fr);gap:1.2rem}
.st-key-semua{align-items:center;margin-top:.6rem}
@media(max-width:900px){
  .grid-langkah,.grid-kartu.ringkas{grid-template-columns:repeat(2,1fr)}
  .st-key-hero [data-testid="stElementContainer"]:has(.foto-hero){display:none}
  .st-key-hero [data-testid="stElementContainer"]:not(:has(.foto-hero)){max-width:100%}
}

/* banner terisi, jarak atas kecil */
.block-container{padding-top:1rem}
[data-testid="stHeader"]{height:0;min-height:0}
.st-key-hero [data-testid="stElementContainer"]:has(.foto-hero){width:40%;height:calc(100% - 2rem);right:1rem;top:1rem;transform:none}
.foto-hero{display:grid;grid-template-columns:1.3fr 1fr;grid-template-rows:1fr 1fr;gap:.6rem;height:100%;border:0;border-radius:0}
.st-key-hero .foto-hero img{width:100%;height:100%;min-height:0;object-fit:cover;border-radius:14px}
.st-key-hero .foto-hero img:first-child{grid-row:span 2}
.st-key-hero [data-testid="stElementContainer"]:not(:has(.foto-hero)){max-width:56%}
@media(max-width:900px){
  .block-container{padding-top:3rem}
  .st-key-hero [data-testid="stElementContainer"]:not(:has(.foto-hero)){max-width:100%}
}

/* kartu keterangan hasil */
.hasil{background:#fff;border:1px solid #dde9da;border-radius:14px;padding:1rem 1.1rem}
.hasil-nama{font-size:1.25rem;font-weight:800;color:#1f3d22;margin-bottom:.6rem}
.hasil-nama::before{content:"";display:inline-block;width:.65rem;height:.65rem;border-radius:50%;background:var(--w);margin-right:.5rem}
.hasil .baris{display:flex;justify-content:space-between;gap:1rem;padding:.45rem 0;border-top:1px solid #edf3eb;font-size:.88rem}
.hasil .baris span{color:#6a746d}.hasil .baris b{color:#24221f;text-align:right}
.meter{height:6px;border-radius:9px;background:#e3f1e1;overflow:hidden}
.meter i{display:block;height:100%;background:#2e7d32}
[data-testid="stExpander"] details{border-radius:14px;border-color:#dde9da;background:#fff}
</style>""", unsafe_allow_html=True)


# ---------- Data ----------
@st.cache_data(show_spinner=False)
def uri(path):
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()


ENSIKLOPEDIA = [
    {**{k: v for k, v in d.items() if k != "kata_kunci"},
     "ringkasan": penyakit.DETAIL[d["id"]][0], "pemicu": penyakit.DETAIL[d["id"]][1]}
    for d in penyakit.DAFTAR if d["id"] in penyakit.DETAIL]


def kategori(info):
    for kata, nama in (("Jamur", "Jamur"), ("Oomycete", "Jamur"), ("Bakteri", "Bakteri"),
                       ("Virus", "Virus"), ("Hama", "Hama")):
        if info["penyebab"].startswith(kata):
            return nama
    return "Sehat"


def rincian(info):
    for judul, kunci in (("Gejala", "gejala"), ("Penanganan", "penanganan"), ("Pencegahan", "pencegahan")):
        if info[kunci]:
            st.markdown(f"**{judul}**\n" + "\n".join(f"- {x}" for x in info[kunci]))


# ---------- Deteksi ----------
@st.cache_resource(show_spinner="Memuat model…")
def muat_model(path, _versi):
    from ultralytics import YOLO
    return YOLO(path)


def buka_gambar(data):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


@st.cache_data(show_spinner=False, max_entries=200)
def porsi_daun(data):
    """Porsi piksel berwarna daun (hijau, kuning, cokelat). Foto buah, benda, atau orang nilainya sangat kecil."""
    g = buka_gambar(data)
    g.thumbnail((256, 256))
    h, s, v = (np.asarray(c, dtype=np.int16) for c in g.convert("HSV").split())
    return float(((h >= 18) & (h <= 125) & (s >= 45) & (v >= 35)).mean())


@st.cache_data(show_spinner=False, max_entries=200)
def prediksi(data, path, versi, conf, iou):
    r = muat_model(path, versi).predict(buka_gambar(data), conf=conf, iou=iou, imgsz=640, verbose=False)[0]
    return sorted(({"kelas": r.names[int(b.cls)], "conf": float(b.conf), "box": b.xyxy[0].tolist()}
                   for b in r.boxes), key=lambda x: -x["conf"])


def gambar_kotak(gambar, deteksi):
    hasil = gambar.copy()
    d = ImageDraw.Draw(hasil)
    skala = max(max(hasil.size) / 640, 0.55)
    font = ImageFont.load_default(size=max(10, round(15 * skala)))
    for x in deteksi:
        info = penyakit.cari(x["kelas"])
        x1, y1, x2, y2 = x["box"]
        warna, teks = WARNA[info["tingkat"]], f"{x['kelas'].replace('_', ' ')} {x['conf']:.0%}"
        d.rectangle(x["box"], outline=warna, width=max(2, round(3 * skala)))
        _, _, w, h = d.textbbox((0, 0), teks, font=font)
        tx, ty = max(0, min(x1, hasil.width - w - 8)), max(0, y1 - h - 8)
        d.rectangle([tx, ty, tx + w + 8, ty + h + 8], fill=warna)
        d.text((tx + 4, ty + 3), teks, fill="white", font=font)
    return hasil


def png(gambar):
    buf = io.BytesIO()
    gambar.save(buf, "PNG")
    return buf.getvalue()


# ---------- Halaman ----------
def banner(atas, judul, teks=""):
    st.markdown(f'<div class="banner"><div class="atas">{escape(atas)}</div>'
                f'<div class="banner-judul">{escape(judul)}</div>'
                + (f'<p>{escape(teks)}</p>' if teks else "") + '</div>', unsafe_allow_html=True)


def kartu(p):
    return (f'<a class="kartu" href="penyakit?id={p["id"]}" target="_self">'
            f'<div class="foto" role="img" aria-label="{escape(p["nama"])}" '
            f'style="background-image:url({uri(str(FOTO / (p["id"] + "_1.jpg")))})"></div>'
            f'<div class="kartu-isi"><div class="kartu-nama">{escape(p["nama"])}</div>'
            f'<span class="label" style="color:{WARNA[p["tingkat"]]}">{kategori(p)}</span></div></a>')


def judul(teks):
    st.markdown(f'<div class="judul-seksi"><img src="data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20viewBox%3D%270%200%2048%2034%27%3E%3Cpath%20d%3D%27M2%208C18%206%2028%2016%2024%2032C10%2032%202%2022%202%208Z%27%20fill%3D%27%233f7a35%27/%3E%3Cpath%20d%3D%27M46%202C30%202%2020%2014%2025%2032C40%2030%2047%2018%2046%202Z%27%20fill%3D%27%235b9443%27/%3E%3C/svg%3E" alt="">{teks}</div>', unsafe_allow_html=True)


def beranda():
    with st.container(key="hero"):
        st.markdown('<div class="foto-hero">' + "".join(
            f'<img src="{uri(str(FOTO / n))}" alt="Contoh daun tomat">'
            for n in ("septoria_1.jpg", "bacterial_spot_1.jpg", "yellow_curl_2.jpg")) + "</div>",
            unsafe_allow_html=True)
        st.markdown('<div class="nama-hero"><b>Tomato</b>Care</div>'
                    '<div class="sub-hero">Deteksi Penyakit Daun Tomat</div>'
                    '<div class="teks-hero">Jaga kesehatan tanaman tomat Anda dengan deteksi cepat dan akurat!</div>',
                    unsafe_allow_html=True)
        if st.button("Mulai Deteksi  ›", type="primary", icon=":material/search:"):
            st.switch_page(hal_deteksi)

    judul("Cara Menggunakan")
    langkah = [("data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20viewBox%3D%270%200%2024%2024%27%3E%3Cpath%20fill%3D%27%232e7d32%27%20d%3D%27M3%204h18v16H3zM5%2018h14l-4-6-3%204-2-2zM8%207a2%202%200%20100%204%202%202%200%20000-4z%27/%3E%3C/svg%3E", "Unggah Foto Daun", "Pilih gambar daun tomat dari perangkat Anda"),
               ("data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20viewBox%3D%270%200%2024%2024%27%3E%3Cpath%20fill%3D%27%232e7d32%27%20d%3D%27M10%202h4l1%203%203-1%203%204-2%202v4l2%202-3%204-3-1-1%203h-4l-1-3-3%201-3-4%202-2v-4L2%208l3-4%203%201zM12%208a4%204%200%20100%208%204%204%200%20000-8z%27/%3E%3C/svg%3E", "Proses Deteksi", "Sistem akan menganalisis gambar Anda"),
               ("data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20viewBox%3D%270%200%2024%2024%27%3E%3Cpath%20fill%3D%27%232e7d32%27%20d%3D%27M12%202a10%2010%200%20100%2020%2010%2010%200%20000-20zm-2%2015l-5-5%202-2%203%203%207-7%202%202z%27/%3E%3C/svg%3E", "Lihat Hasil", "Dapatkan hasil deteksi penyakit daun tomat"),
               ("data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20viewBox%3D%270%200%2024%2024%27%3E%3Cpath%20fill%3D%27%232e7d32%27%20d%3D%27M9%202h6v8h4l-7%207-7-7h4zM4%2019h16v3H4z%27/%3E%3C/svg%3E", "Unduh Hasil", "Simpan hasil deteksi ke perangkat Anda")]
    st.markdown('<div class="grid-langkah">' + "".join(
        f'<div class="langkah"><div class="no">{n}</div><img src="{g}" alt=""><h4>{j}</h4><p>{t}</p></div>'
        for n, (g, j, t) in enumerate(langkah, 1)) + "</div>", unsafe_allow_html=True)

    judul("Jenis Penyakit Daun Tomat")
    pilihan = ("early_blight", "late_blight", "leaf_mold", "healthy")
    st.markdown('<div class="grid-kartu ringkas">' + "".join(
        kartu(p) for p in ENSIKLOPEDIA if p["id"] in pilihan) + "</div>", unsafe_allow_html=True)
    if st.button("Lihat semua penyakit", key="semua"):
        st.switch_page(hal_penyakit)


def deteksi():
    banner("Deteksi penyakit daun", "Periksa daun",
           "Unggah satu atau banyak foto daun tomat. Semua diproses di komputer ini.")
    daftar_model = sorted(MODELS.glob("*.pt"))
    if not daftar_model:
        st.error("Model belum ada. Salin `best_yolo11s.pt` ke folder `website/models`, lalu muat ulang halaman.")
        return
    st.session_state.setdefault("jepretan", {})
    st.session_state.setdefault("kunci_unggah", 0)

    with st.container(border=True, key="kt-atur"):
        a, b, c, d = st.columns(4, gap="medium")
        model = a.selectbox("Model", daftar_model, format_func=lambda p: p.stem.replace("best_", "").upper())
        conf = b.slider("Ambang keyakinan", 0.30, 0.95, 0.50, 0.05,
                         help="Naikkan bila terlalu banyak kotak; turunkan bila tidak ada yang terdeteksi.")
        iou = c.slider("Ambang tumpang tindih (IoU)", 0.10, 0.90, 0.70, 0.05,
                        help="Semakin kecil, kotak yang saling menimpa semakin banyak dibuang.")
        sumber = d.radio("Sumber foto", ["Unggah file", "Kamera"], horizontal=True)

    with st.container():
        foto = []
        if sumber == "Unggah file":
            berkas = st.file_uploader("Seret beberapa foto ke sini", type=["jpg", "jpeg", "png", "webp"],
                                      accept_multiple_files=True, key=f"unggah{st.session_state.kunci_unggah}")
            foto = [(f.name, f.getvalue()) for f in berkas]
        else:
            jepret = st.camera_input("Potret daun, lalu tambahkan ke daftar")
            if jepret and st.button("Tambahkan ke daftar", type="primary"):
                data = jepret.getvalue()
                st.session_state.jepretan[hashlib.md5(data).hexdigest()] = data
            foto = [(f"kamera_{i}.jpg", d) for i, d in enumerate(st.session_state.jepretan.values(), 1)]

        if not foto:
            st.info("Belum ada foto yang dipilih.")
            return
        if st.button("Hapus semua foto"):
            st.session_state.jepretan = {}
            st.session_state.kunci_unggah += 1
            st.rerun()
        if len(foto) > MAKS_FOTO:
            st.warning(f"Hanya {MAKS_FOTO} foto pertama yang diproses.")
            foto = foto[:MAKS_FOTO]

        semua, gagal = [], []
        batang = st.progress(0.0, "Menganalisis foto…")
        for i, (nama, data) in enumerate(foto, 1):
            try:
                gambar = buka_gambar(data)
            except OSError:
                gagal.append(nama)
                continue
            det = []
            if porsi_daun(data) >= MIN_DAUN:
                det = prediksi(data, str(model), model.stat().st_mtime, conf, iou)
                if det and det[0]["conf"] < MIN_UTAMA:
                    det = []
            # det kosong = bukan daun tomat: tidak ada kotak dan tidak ada hasil
            semua.append((nama, gambar, det, gambar_kotak(gambar, det) if det else None))
            batang.progress(i / len(foto), f"Menganalisis foto {i} dari {len(foto)}")
        batang.empty()
        if gagal:
            st.error("Tidak bisa dibaca: " + ", ".join(gagal))
        if not semua:
            return

        rekap = []
        for nama, _, det, _ in semua:
            info = penyakit.cari(det[0]["kelas"]) if det else None
            rekap.append({"Foto": nama, "Hasil utama": info["nama"] if info else "Bukan daun tomat",
                          "Keyakinan": f"{det[0]['conf']:.1%}" if det else "-", "Jumlah objek": len(det)})
        sakit = sum(any(penyakit.cari(x["kelas"])["tingkat"] != "sehat" for x in det) for _, _, det, _ in semua)

        st.subheader("Ringkasan")
        a, b, c = st.columns(3)
        a.metric("Foto diperiksa", len(semua))
        b.metric("Foto bergejala", sakit)
        c.metric("Bukan daun tomat", sum(not det for _, _, det, _ in semua))
        tabel = pd.DataFrame(rekap)
        st.dataframe(tabel, hide_index=True, width="stretch")

        valid = [(n, h) for n, _, det, h in semua if det]
        a, b = st.columns(2)
        a.download_button("Unduh rekap (CSV)", tabel.to_csv(index=False).encode("utf-8-sig"),
                          "rekap_deteksi.csv", "text/csv", width="stretch")
        if valid:
            arsip = io.BytesIO()
            with zipfile.ZipFile(arsip, "w") as z:
                for i, (nama, hasil) in enumerate(valid, 1):
                    z.writestr(f"{i:02d}_{Path(nama).stem}.png", png(hasil))
            b.download_button("Unduh semua gambar hasil (ZIP)", arsip.getvalue(),
                              "hasil_deteksi.zip", "application/zip", width="stretch")

        st.subheader("Rincian per foto")
        for i, (nama, gambar, det, hasil) in enumerate(semua, 1):
            with st.container(border=True, key=f"kt-foto{i}"):
                st.text(f"{i}. {nama}")
                if not det:
                    st.image(gambar, width=320)
                    st.warning("Foto ini tidak terdeteksi sebagai daun tomat, jadi tidak ada hasil yang ditampilkan. "
                               "Gunakan foto daun tomat yang jelas dan diambil dari dekat.")
                    continue
                x, y, z = st.columns([1, 1, 1.4], gap="medium")
                x.image(gambar, caption="Foto asli", width="stretch")
                y.image(hasil, caption="Hasil deteksi", width="stretch")
                with z:
                    for kelas in dict.fromkeys(d["kelas"] for d in det):
                        info = penyakit.cari(kelas)
                        grup = [d for d in det if d["kelas"] == kelas]
                        st.markdown(f'<div class="hasil" style="--w:{WARNA[info["tingkat"]]}">'
                                    f'<div class="hasil-nama">{escape(info["nama"])}</div>'
                                    f'<div class="baris"><span>Penyebab</span><b>{escape(info["penyebab"])}</b></div>'
                                    f'<div class="baris"><span>Area terdeteksi</span><b>{len(grup)}</b></div>'
                                    f'<div class="baris"><span>Keyakinan</span><b>{grup[0]["conf"]:.1%}</b></div>'
                                    f'<div class="meter"><i style="width:{grup[0]["conf"]:.1%}"></i></div></div>',
                                    unsafe_allow_html=True)
                        with st.expander("Gejala dan penanganan"):
                            rincian(info)
        st.caption("Hasil hanya alat bantu, bukan diagnosis pasti. Konfirmasikan ke penyuluh pertanian sebelum memakai pestisida.")


def ensiklopedia():
    pilih = st.query_params.get("id")
    p = next((x for x in ENSIKLOPEDIA if x["id"] == pilih), None)
    if p:
        if st.button("← Kembali ke daftar"):
            st.query_params.clear()
            st.rerun()
        banner(kategori(p), p["nama"], p["ilmiah"])
        for n, kolom in enumerate(st.columns(3), 1):
            kolom.image(str(FOTO / f"{p['id']}_{n}.jpg"), caption=f"Contoh {n}", width="stretch")
        a, b = st.columns([1.6, 1], gap="large")
        with a:
            st.markdown(f"#### {p['ringkasan']}")
            rincian(p)
        with b, st.container(border=True, key="kt-info"):
            st.markdown(f"**Penyebab**  \n{p['penyebab']}")
            st.markdown(f"**Kondisi pemicu**  \n{p['pemicu']}")
            st.markdown(f"**Tingkat risiko**  \n{p['tingkat'].capitalize()}")
        return

    banner("Ensiklopedia", "Penyakit daun tomat", "Kenali ciri tiap penyakit sebelum menentukan penanganan.")
    a, b = st.columns([1.4, 1])
    cari = a.text_input("Cari", placeholder="Nama penyakit atau gejala, mis. bercak", label_visibility="collapsed")
    jenis = b.segmented_control("Kategori", ["Semua", "Jamur", "Bakteri", "Virus", "Hama", "Sehat"],
                                default="Semua", label_visibility="collapsed") or "Semua"
    cocok = [x for x in ENSIKLOPEDIA
             if (jenis == "Semua" or kategori(x) == jenis)
             and cari.lower() in json.dumps(x, ensure_ascii=False).lower()]
    if not cocok:
        st.info("Tidak ada yang cocok dengan pencarian.")
    for awal in range(0, len(cocok), 3):
        for kolom, x in zip(st.columns(3, gap="medium"), cocok[awal:awal + 3]):
            with kolom, st.container(border=True, key=f"kt-{x['id']}"):
                st.markdown(f'<div class="foto" role="img" aria-label="{escape(x["nama"])}" style="background-image:url({uri(str(FOTO / (x["id"] + "_1.jpg")))})"></div>'
                            f'<div class="nama">{escape(x["nama"])}</div><div class="latin">{escape(x["ilmiah"])}</div>'
                            f'<span class="label" style="color:{WARNA[x["tingkat"]]}">{kategori(x)}</span>'
                            f'<p style="min-height:4.8em;font-size:.92rem;margin-top:.5rem">{escape(x["ringkasan"])}</p>',
                            unsafe_allow_html=True)
                if st.button("Baca selengkapnya", key=x["id"], width="stretch"):
                    st.query_params["id"] = x["id"]
                    st.rerun()


hal_beranda = st.Page(beranda, title="Beranda", default=True)
hal_deteksi = st.Page(deteksi, title="Periksa Daun", url_path="deteksi")
hal_penyakit = st.Page(ensiklopedia, title="Ensiklopedia Penyakit", url_path="penyakit")
halaman = [hal_beranda, hal_deteksi, hal_penyakit]
aktif = st.navigation(halaman, position="hidden")
LOGO = "data:image/svg+xml,%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20viewBox%3D%270%200%20100%2070%27%3E%3Cpath%20d%3D%27M2%2024C28%2024%2044%2040%2042%2066C18%2066%204%2050%202%2024Z%27%20fill%3D%27%2324522b%27/%3E%3Cpath%20d%3D%27M92%2018C62%2018%2044%2038%2048%2066C76%2066%2092%2046%2092%2018Z%27%20fill%3D%27%2324522b%27/%3E%3Cpath%20d%3D%27M50%2010C76-6%20108%2020%2094%2052%27%20fill%3D%27none%27%20stroke%3D%27%232e7d32%27%20stroke-width%3D%275%27%20stroke-linecap%3D%27round%27/%3E%3C/svg%3E"
with st.sidebar:
    st.markdown(f'<div class="merek"><img src="{LOGO}" alt=""><b>Tomato</b>Care<small>Deteksi &amp; Peduli<br>Daun Tomat</small></div>',
                unsafe_allow_html=True)
    for i, (h, ikon) in enumerate(zip(halaman, ("home", "search", "menu_book"))):
        with st.container(key=f"{'aktif' if h.title == aktif.title else 'menu'}{i}"):
            st.page_link(h, icon=f":material/{ikon}:", width="stretch")
    st.divider()
    st.markdown('<div class="info"><b>ⓘ Tentang Aplikasi</b>TomatoCare membantu mendeteksi penyakit daun tomat secara otomatis menggunakan model YOLO11s.</div>', unsafe_allow_html=True)
    st.markdown('<div class="versi">TomatoCare v1.0<br>© 2026</div>', unsafe_allow_html=True)
aktif.run()
