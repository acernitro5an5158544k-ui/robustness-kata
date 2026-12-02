"""
Dashboard Streamlit: Analisis Robustness Pengenal Kata pada Noise Elektronika
Matematika 3 - D4 Teknik Elektronika
Pipeline: WAV -> validasi/sampling -> preprocessing -> MFCC (FFT, filterbank mel, DCT) -> SVM -> evaluasi vs SNR
Jalankan: streamlit run app.py
"""
import io, glob, os, re, datetime
from math import gcd
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import resample_poly, spectrogram
from scipy.fft import rfft, rfftfreq, dct
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import zipfile, tarfile, shutil, urllib.request
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # pastikan path relatif = folder repo

DATA_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
DEFAULT_CLASSES = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
PIPE_VER = "v5"  # naikkan bila preprocessing berubah, agar cache lama tidak terpakai


@st.cache_resource(show_spinner=False)
def ensure_data(url=DATA_URL, per_class=100):
    """Siapkan folder subset: dataset_mini (100/kelas) atau dataset_<n>. Pakai yang ada, zip, atau unduh dari sumber resmi."""
    out = "dataset_mini" if per_class == 100 else f"dataset_{per_class}"
    if os.path.isdir(out) and os.listdir(out):
        return out
    if per_class == 100 and os.path.exists("dataset_mini.zip"):
        zipfile.ZipFile("dataset_mini.zip").extractall(".")
        return out
    tmp, cnt = out + "_tmp", {c: 0 for c in DEFAULT_CLASSES}
    shutil.rmtree(tmp, ignore_errors=True)
    with urllib.request.urlopen(url, timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:  # streaming: hanya klip yang dibutuhkan yang disimpan
            if not (m.isfile() and m.name.endswith(".wav")):
                continue
            parts = m.name.replace("\\", "/").split("/")
            c = parts[-2] if len(parts) >= 2 else ""
            if c in cnt and cnt[c] < per_class:
                os.makedirs(os.path.join(tmp, c), exist_ok=True)
                with open(os.path.join(tmp, c, parts[-1]), "wb") as f:
                    f.write(t.extractfile(m).read())
                cnt[c] += 1
                if all(v >= per_class for v in cnt.values()):
                    break
    os.rename(tmp, out)
    return out


SR, N = 16000, 16000  # target sampling rate 16 kHz, panjang 1 detik
NOISES = ["White (termal)", "Hum 50 Hz + harmonik", "Pink (flicker 1/f)", "Impuls (spike switching)"]

st.set_page_config(page_title="Robustness Pengenal Kata", layout="wide")

if not (os.path.isdir("dataset_mini") and os.listdir("dataset_mini")) and not os.path.isdir("speech_commands_v0.02"):
    try:
        with st.spinner("Menyiapkan dataset (hanya pertama kali, sekitar 1-3 menit)..."):
            ensure_data()
    except Exception as e:
        st.error(f"Gagal menyiapkan dataset otomatis: {e}")
else:
    if not os.path.isdir("speech_commands_v0.02"):
        ensure_data()


# ---------------------------------------------------------------- audio I/O
def _decode(src):
    """Baca WAV (path/bytes), validasi format, ubah ke mono float 16 kHz (tanpa dipotong)."""
    sr, x = wavfile.read(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    info = {"sr_asli": sr, "kanal": 1 if x.ndim == 1 else x.shape[1], "dtype": str(x.dtype),
            "durasi_s": round(len(x) / sr, 3)}
    if x.dtype.kind in "iu":
        x = (x.astype(np.float64) - (128 if x.dtype == np.uint8 else 0)) / float(np.iinfo(x.dtype).max + 1)
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g)
    return x, info


def crop_1s(x, mode="1 detik pertama"):
    """Jadikan tepat 1 detik: pad jika pendek; jika panjang ambil jendela terkeras atau awal. Lalu normalisasi."""
    if len(x) < N:
        x = np.pad(x, (0, N - len(x)))
    elif len(x) > N:
        if mode.startswith("1 detik paling keras"):
            c = np.concatenate([[0.0], np.cumsum(x ** 2)])
            st0 = int(np.argmax(c[N:] - c[:-N]))  # energi tiap jendela 1 s
            x = x[st0:st0 + N]
        else:
            x = x[:N]
    m = np.max(np.abs(x))
    return x / m if m > 0 else x


def center_word(x, db=-30):
    """Geser klip agar kata (daerah aktif menurut energi frame) berada di tengah jendela 1 detik."""
    win, hop = 400, 160
    fr = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    e = np.sum(fr ** 2, axis=1) + 1e-12
    act = np.where(e > e.max() * 10 ** (db / 10))[0]
    if len(act) == 0:
        return x
    shift = len(x) // 2 - (act[0] * hop + act[-1] * hop + win) // 2
    out = np.zeros_like(x)
    if shift >= 0:
        out[shift:] = x[:len(x) - shift]
    else:
        out[:len(x) + shift] = x[-shift:]
    return out


def read_wav(src):
    """Baca WAV -> mono float 16 kHz, tepat 1 detik (potong/pad), ternormalisasi, kata di tengah."""
    x, info = _decode(src)
    return center_word(crop_1s(x, "1 detik pertama")), info


def guess_label(name, known):
    m = re.match(r"[A-Za-z]+", os.path.basename(name))
    w = m.group(0).lower() if m else ""
    return w if w in known else ""


@st.cache_data(show_spinner=False)
def load_own(items, mode, ver):
    out = []
    for name, b in items:
        try:
            x, info = _decode(b)
            out.append({"nama": name, "x": center_word(crop_1s(x, mode)), "durasi_s": info["durasi_s"], "sr_asli": info["sr_asli"]})
        except Exception as e:
            out.append({"nama": name, "error": str(e)})
    return out


@st.cache_data(show_spinner="Membaca dataset...")
def load_dataset(root, classes, per_class, ver):
    X, y, bad = [], [], 0
    for c in classes:
        files = sorted(glob.glob(os.path.join(root, c, "*.wav")))[:per_class]
        for f in files:
            try:
                X.append(read_wav(f)[0]); y.append(c)
            except Exception:
                bad += 1
    return np.array(X, dtype=np.float32), np.array(y), bad


# ---------------------------------------------------------------- noise (model elektronika)
def add_noise(x, snr_db, kind, seed=0):
    """Tambahkan noise dengan SNR (dB) = 10 log10(Ps/Pn)."""
    if snr_db is None:
        return x
    rng = np.random.default_rng(seed)
    t = np.arange(len(x)) / SR
    if kind == NOISES[0]:
        n = rng.standard_normal(len(x))
    elif kind == NOISES[1]:
        n = sum(np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 6.28)) / k for k in (1, 2, 3, 4, 5))
    elif kind == NOISES[2]:
        W = rfft(rng.standard_normal(len(x)))
        f = np.maximum(rfftfreq(len(x), 1 / SR), 1.0)
        n = np.fft.irfft(W / np.sqrt(f), len(x))
    else:
        n = np.zeros(len(x)); idx = rng.choice(len(x), 40, replace=False)
        n[idx] = rng.choice([-1, 1], 40) * rng.uniform(0.5, 1, 40)
    ps, pn = np.mean(x ** 2), np.mean(n ** 2)
    return x + n * np.sqrt(ps / (pn * 10 ** (snr_db / 10) + 1e-20))


# ---------------------------------------------------------------- fitur MFCC
def mel_fb(n_mels, n_fft, sr):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(0, hz2mel(sr / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c): fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r): fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb


FB = mel_fb(26, 512, SR)


def logmel(x):
    """Pre-emphasis -> framing 25 ms/10 ms -> Hamming -> |FFT|^2 -> filterbank mel -> log."""
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    win, hop = 400, 160
    n_fr = 1 + (len(x) - win) // hop
    fr = np.stack([x[i * hop:i * hop + win] for i in range(n_fr)]) * np.hamming(win)
    P = np.abs(rfft(fr, 512)) ** 2 / 512
    return np.log(P @ FB.T + 1e-10)  # (frame, 26)


def mfcc(x, n_mfcc=13):
    """MFCC = DCT-II dari log-mel."""
    return dct(logmel(x), type=2, axis=1, norm="ortho")[:, :n_mfcc]  # (frame, n_mfcc)


FEAT_MODES = ["Lanjutan (segmen waktu + delta)", "Log-mel (segmen waktu)", "Dasar (mean + std)"]


def feat_basic(x, n_mfcc=13):
    """Dasar: mean + std tiap koefisien MFCC (26 dimensi). Urutan bunyi dalam kata hilang."""
    C = mfcc(x, n_mfcc)
    return np.concatenate([C.mean(0), C.std(0)])


def feat_adv(x, n_mfcc=13, n_seg=5):
    """Lanjutan: MFCC dan delta-nya dirata-rata per segmen waktu pada 0,8 s bagian tengah (kata sudah
    dipusatkan), ditambah std. Mempertahankan urutan bunyi (143 dimensi)."""
    C = mfcc(x, n_mfcc)
    D = np.gradient(C, axis=0)
    seg = lambda M: np.stack([p.mean(0) for p in np.array_split(M[9:89], n_seg)]).ravel()
    return np.concatenate([seg(C), seg(D), C.std(0)])


def feat_mel(x, n_seg=6):
    """Log-mel dirata-rata per segmen waktu (relatif terhadap puncak, kebal gain) + std. 182 dimensi."""
    M = logmel(x)
    M = M - M.max()
    seg = lambda A: np.stack([p.mean(0) for p in np.array_split(A[9:89], n_seg)]).ravel()
    return np.concatenate([seg(M), M.std(0)])


def fmode():
    return st.session_state.get("cfg", {}).get("fitur", MODE)


def feat(x, mode=None):
    mode = mode or fmode()
    if mode.startswith("Lanjutan"):
        return feat_adv(x)
    if mode.startswith("Log-mel"):
        return feat_mel(x)
    return feat_basic(x)


def feats(X, snr=None, kind=NOISES[0], seed=0, mode=None):
    mode = mode or fmode()
    return np.array([feat(add_noise(x, snr, kind, seed + i), mode) for i, x in enumerate(X)])


# ---------------------------------------------------------------- plot helper
def plot_signal(x, title=""):
    fig, ax = plt.subplots(1, 3, figsize=(15, 3))
    ax[0].plot(np.arange(len(x)) / SR, x, lw=.6); ax[0].set_title("Waveform " + title); ax[0].set_xlabel("t (s)")
    X = np.abs(rfft(x * np.hanning(len(x)))) / len(x)
    ax[1].plot(rfftfreq(len(x), 1 / SR), 20 * np.log10(X + 1e-9), lw=.6)
    ax[1].set_title("Spektrum FFT (dB)"); ax[1].set_xlabel("Hz")
    f, t, S = spectrogram(x, SR, nperseg=400, noverlap=240)
    ax[2].pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="auto"); ax[2].set_title("Spektrogram"); ax[2].set_xlabel("t (s)")
    fig.tight_layout(); return fig


def log_hist(**kw):
    st.session_state.setdefault("hist", []).append({"waktu": datetime.datetime.now().strftime("%H:%M:%S"), **kw})


# ================================================================= UI
st.title("Analisis Robustness Pengenal Kata pada Noise Elektronika")
st.caption("MFCC + SVM | evaluasi akurasi terhadap SNR | prototipe indikatif, bukan sertifikasi alat.")

with st.sidebar:
    st.header("Data")
    size = st.selectbox("Klip per kelas (sumber resmi)", [100, 200, 300], key="size",
                        help="100 = bawaan repo. 200/300 diunduh otomatis sekali (1-4 menit) dan umumnya menaikkan akurasi.")
    droot = "dataset_mini" if size == 100 else f"dataset_{size}"
    if size != 100 and not (os.path.isdir(droot) and os.listdir(droot)):
        try:
            with st.spinner(f"Mengunduh {size} klip/kelas dari sumber resmi..."):
                ensure_data(per_class=size)
        except Exception as e:
            st.error(f"Gagal mengunduh: {e}")
            droot = "dataset_mini"
    if not os.path.isdir(droot):
        droot = "speech_commands_v0.02"
    root = st.text_input("Folder Speech Commands", droot,
                         help="Struktur: <folder>/<kelas>/*.wav. Tambahkan rekaman sendiri sebagai folder kelas baru.")
    avail = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith("_")) \
        if os.path.isdir(root) else []
    default = [c for c in ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"] if c in avail]
    classes = st.multiselect("Kelas kata", avail, default)
    per_class = st.slider("Maks. klip per kelas", 20, 500, size, 10)
    st.header("Sampel sendiri")
    own_files = st.file_uploader("Unggah WAV untuk diuji (boleh banyak)", type=["wav"], accept_multiple_files=True, key="own",
                                 help="Sampel dipakai di tab Sinyal, Latih, Prediksi, dan Robustness.")
    crop_mode = st.radio("Jika file lebih dari 1 detik", ["1 detik paling keras", "1 detik pertama"],
                         help="Model dilatih dengan klip 1 detik. Pilih bagian yang diambil dari file panjang.")
    st.header("Model SVM")
    MODE = st.selectbox("Fitur", FEAT_MODES, help="Lanjutan mempertahankan urutan bunyi dalam kata; Dasar hanya mean+std.")
    kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"])
    C = st.select_slider("C", [0.1, 1, 10, 100], 10)
    gamma = st.select_slider("gamma", ["scale", 0.001, 0.01, 0.1], "scale")
    multi = st.checkbox("Training multi-kondisi (augmentasi noise)", False,
                        help="Latih dengan data bersih + noise SNR 20/10/5 dB untuk membandingkan ketahanan.")
    test_size = st.slider("Porsi data uji", 0.2, 0.5, 0.3, 0.05)

t1, t2, t3, t4, t5, t6 = st.tabs(["1 Data", "2 Sinyal & Fitur", "3 Latih Model", "4 Prediksi",
                                  "5 Robustness vs SNR", "6 Histori & Laporan"])

own_raw = load_own(tuple((f.name, f.getvalue()) for f in own_files), crop_mode, PIPE_VER) if own_files else []
own_ok = [r for r in own_raw if "x" in r]
own_labels = [guess_label(r["nama"], avail) for r in own_ok]

# ---- 1 Data
with t1:
    if not classes:
        st.info("Unduh Speech Commands (tensorflow.org/datasets/catalog/speech_commands), ekstrak, lalu isi folder & kelas di sidebar. "
                "Cek lisensi (CC-BY 4.0) dan pastikan kelas target tersedia; bila tidak, rekam sendiri dan simpan sebagai folder kelas baru.")
    else:
        X, y, bad = load_dataset(root, tuple(classes), per_class, PIPE_VER)
        st.success(f"{len(X)} klip dimuat, {len(classes)} kelas, {bad} file gagal dibaca. Semua dinormalisasi ke 16 kHz mono, 1 detik.")
        st.bar_chart(pd.Series(y).value_counts())
        if own_raw:
            st.subheader("Sampel unggahan saya")
            st.caption("Isi kolom label (nama kata) bila ingin akurasinya dihitung; kosongkan jika tidak diketahui.")
            for r in own_raw:
                if "error" in r:
                    st.error(f"{r['nama']}: {r['error']}")
            if own_ok:
                dfo = pd.DataFrame({"nama": [r["nama"] for r in own_ok], "durasi_asli_s": [r["durasi_s"] for r in own_ok],
                                    "sr_asli": [r["sr_asli"] for r in own_ok], "label": own_labels})
                edo = st.data_editor(dfo, key="own_ed_" + "|".join(r["nama"] for r in own_ok), hide_index=True,
                                     disabled=["nama", "durasi_asli_s", "sr_asli"])
                own_labels = [str(v or "").strip().lower() for v in edo["label"]]
        up = st.file_uploader("Validasi file WAV sendiri", type=["wav"], key="val")
        if up:
            try:
                _, info = read_wav(up.getvalue()); st.json(info)
                if info["sr_asli"] != SR:
                    st.warning("Sampling rate akan di-resample ke 16 kHz.")
                else:
                    st.success("Format sesuai.")
            except Exception as e:
                st.error(f"File tidak valid: {e}")

OWN = [{"nama": r["nama"], "x": r["x"], "label": l} for r, l in zip(own_ok, own_labels)]

if not classes:
    st.stop()

# ---- 2 Sinyal & fitur
with t2:
    src2 = st.radio("Sumber sampel", ["Dataset", "Unggahan saya"], horizontal=True, key="src2") if OWN else "Dataset"
    if src2 == "Unggahan saya":
        j2 = st.selectbox("File unggahan", range(len(OWN)), format_func=lambda k: OWN[k]["nama"], key="j2")
        x0, ket = OWN[j2]["x"], f"{OWN[j2]['nama']} (label: {OWN[j2]['label'] or '-'})"
        c2, c3 = st.columns(2)
    else:
        c0, c1, c2, c3 = st.columns(4)
        cls2 = c0.selectbox("Pilih kelas", sorted(set(y)), key="cls2")
        idx2 = np.where(y == cls2)[0]
        k2 = c1.number_input(f"Klip ke- (1-{len(idx2)})", 1, len(idx2), 1)
        x0, ket = X[int(idx2[k2 - 1])], f"kelas {cls2}"
    kind = c2.selectbox("Jenis noise", NOISES)
    snr = c3.slider("SNR (dB)", -10, 30, 10)
    xn = add_noise(x0, snr, kind)
    st.write(f"Sampel: **{ket}**")
    ca, cb = st.columns(2)
    ca.pyplot(plot_signal(x0, "(bersih)")); cb.pyplot(plot_signal(xn, f"(SNR {snr} dB)"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 3))
    for a, s_, tt in zip(ax, (x0, xn), ("MFCC bersih", "MFCC noisy")):
        a.imshow(mfcc(s_).T, aspect="auto", origin="lower"); a.set_title(tt)
    st.pyplot(fig)
    col_a, col_b = st.columns(2)
    col_a.write("Audio bersih"); col_a.audio(x0, sample_rate=SR)
    col_b.write("Audio ber-noise"); col_b.audio(xn, sample_rate=SR)

# ---- 3 Latih
def build_model():
    return make_pipeline(StandardScaler(), SVC(kernel=kernel, C=C, gamma=gamma, probability=True))


with t3:
    own_lab = [o for o in OWN if o["label"]]
    own_train = st.checkbox(f"Sertakan {len(own_lab)} sampel unggahan berlabel pada data latih", False,
                            help="Berguna untuk kelas baru. Sampel yang ikut dilatih sebaiknya tidak dipakai sebagai data uji.") if own_lab else False
    if st.button("Latih model", type="primary"):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
        if own_train:
            Xtr = np.vstack([Xtr, np.array([o["x"] for o in own_lab], dtype=np.float32)])
            ytr = np.concatenate([ytr, np.array([o["label"] for o in own_lab])])
        with st.spinner("Ekstraksi fitur & training..."):
            F, L = feats(Xtr, mode=MODE), ytr
            if multi:
                for s in (20, 10, 5):
                    F = np.vstack([F, feats(Xtr, s, NOISES[0], 100 + s, mode=MODE)]); L = np.concatenate([L, ytr])
            model = build_model().fit(F, L)
            acc = accuracy_score(yte, model.predict(feats(Xte, mode=MODE)))
        st.session_state.update(model=model, Xte=Xte, yte=yte, classes=sorted(set(ytr)),
                                cfg=dict(fitur=MODE, kernel=kernel, C=C, gamma=gamma, multi=multi, n=len(X), sampel_unggahan_dilatih=int(own_train)))
        log_hist(aksi="latih", detail=f"{MODE}, {kernel}, C={C}, gamma={gamma}, multi={multi}", akurasi=round(acc, 4))
    if "model" in st.session_state:
        m, Xte, yte = st.session_state.model, st.session_state.Xte, st.session_state.yte
        pr = m.predict(feats(Xte))
        st.metric("Akurasi uji (bersih)", f"{accuracy_score(yte, pr):.3f}")
        st.dataframe(pd.DataFrame(classification_report(yte, pr, output_dict=True)).T.round(3))
    st.subheader("Perbandingan model/parameter (data bersih)")
    if st.button("Jalankan perbandingan kernel x C"):
        Xtr, Xte2, ytr, yte2 = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
        Ftr, Fte = feats(Xtr, mode=MODE), feats(Xte2, mode=MODE)
        rows = [{"kernel": k, "C": c, "akurasi": accuracy_score(yte2, make_pipeline(StandardScaler(), SVC(kernel=k, C=c)).fit(Ftr, ytr).predict(Fte))}
                for k in ("linear", "rbf", "poly") for c in (1, 10, 100)]
        df = pd.DataFrame(rows); st.session_state["cmp"] = df
    if "cmp" in st.session_state:
        st.dataframe(st.session_state["cmp"].pivot(index="kernel", columns="C", values="akurasi").round(3))

    st.subheader("Perbandingan fitur dasar vs lanjutan (noise white)")
    if st.button("Bandingkan fitur"):
        Xtr, Xte2, ytr, yte2 = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
        rows = []
        with st.spinner("Menghitung fitur & melatih dua model..."):
            for fm in FEAT_MODES:
                mf = make_pipeline(StandardScaler(), SVC(kernel=kernel, C=C, gamma=gamma)).fit(feats(Xtr, mode=fm), ytr)
                row = {"fitur": fm}
                for s_ in (None, 20, 10, 0):
                    row["bersih" if s_ is None else f"SNR {s_} dB"] = accuracy_score(yte2, mf.predict(feats(Xte2, s_, NOISES[0], 7, mode=fm)))
                rows.append(row)
        st.session_state["cmpf"] = pd.DataFrame(rows)
    if "cmpf" in st.session_state:
        st.dataframe(st.session_state["cmpf"].set_index("fitur").round(3))

    st.subheader("Cari parameter terbaik (C x gamma, kernel rbf)")
    if st.button("Cari parameter terbaik"):
        Xtr, _, ytr, _ = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
        with st.spinner("Grid search 3-fold (bisa 1 menit)..."):
            gs = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                              {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.001, 0.01]}, cv=3)
            gs.fit(feats(Xtr, mode=MODE), ytr)
        g = pd.DataFrame(gs.cv_results_)[["param_svc__C", "param_svc__gamma", "mean_test_score"]]
        g.columns = ["C", "gamma", "akurasi_cv"]
        g["C"], g["gamma"] = g["C"].astype(int), g["gamma"].astype(str)
        st.session_state["grid"] = (g.sort_values("akurasi_cv", ascending=False).reset_index(drop=True), gs.best_params_)
    if "grid" in st.session_state:
        gdf, gbest = st.session_state["grid"]
        st.dataframe(gdf.round(3))
        st.success(f"Terbaik: C = {gbest['svc__C']}, gamma = {gbest['svc__gamma']}. Atur di sidebar, lalu latih ulang.")

# ---- 4 Prediksi
with t4:
    if "model" not in st.session_state:
        st.info("Latih model terlebih dahulu.")
    else:
        mdl = st.session_state.model
        cl = mdl.classes_
        pk, ps = st.columns(2)
        pkind = pk.selectbox("Noise tambahan", ["Tidak ada"] + NOISES)
        psnr = ps.slider("SNR (dB)", -10, 30, 10, key="psnr")
        src4 = st.radio("Sumber sampel", ["Klip uji dataset"] + (["Unggahan saya"] if OWN else []), horizontal=True, key="src4")
        if src4 == "Unggahan saya":
            j4 = st.selectbox("File unggahan", range(len(OWN)), format_func=lambda k: OWN[k]["nama"], key="j4")
            x, src, true_lab = OWN[j4]["x"], OWN[j4]["nama"], OWN[j4]["label"]
        else:
            j = st.slider("Pilih klip uji", 0, len(st.session_state.Xte) - 1, 0)
            x, src, true_lab = st.session_state.Xte[j], f"uji[{j}]", str(st.session_state.yte[j])
        if pkind != "Tidak ada":
            x = add_noise(x, psnr, pkind)
        st.pyplot(plot_signal(x, src)); st.audio(x, sample_rate=SR)
        pr = mdl.predict_proba(feat(x).reshape(1, -1))[0]
        pred = str(cl[pr.argmax()])
        info_lab = (f" | label asli: {true_lab} " + ("(benar)" if pred == true_lab else "(salah)")) if true_lab else ""
        st.success(f"Prediksi: **{pred}** (p = {pr.max():.2f}){info_lab}")
        st.bar_chart(pd.Series(pr, index=cl))
        if st.button("Simpan ke histori"):
            log_hist(aksi="prediksi", detail=f"{src}, {pkind}, SNR={psnr}", akurasi=pred)
        if OWN:
            st.subheader("Uji semua sampel unggahan")
            rows = []
            for o in OWN:
                xx = add_noise(o["x"], psnr, pkind) if pkind != "Tidak ada" else o["x"]
                pp = mdl.predict_proba(feat(xx).reshape(1, -1))[0]
                pl = str(cl[pp.argmax()])
                rows.append({"file": o["nama"], "label": o["label"] or "-", "prediksi": pl, "prob": round(float(pp.max()), 2),
                             "benar": ("ya" if pl == o["label"] else "tidak") if o["label"] else "-"})
            dfp = pd.DataFrame(rows)
            st.dataframe(dfp)
            lab = dfp[dfp["label"] != "-"]
            if len(lab):
                st.metric("Akurasi sampel unggahan berlabel", f"{(lab['prediksi'] == lab['label']).mean():.2f}")

# ---- 5 Robustness
with t5:
    if "model" not in st.session_state:
        st.info("Latih model terlebih dahulu.")
    else:
        sel = st.multiselect("Jenis noise", NOISES, NOISES)
        snrs = st.multiselect("Level SNR (dB)", [30, 20, 10, 5, 0, -5, -10], [30, 20, 10, 5, 0, -5])
        own_lab5 = [o for o in OWN if o["label"]]
        mode5 = st.radio("Data evaluasi", ["Dataset uji"] + (["Sampel unggahan berlabel", "Gabungan"] if own_lab5 else []),
                         horizontal=True, key="mode5")
        if st.button("Evaluasi robustness", type="primary"):
            m, Xte, yte = st.session_state.model, st.session_state.Xte, st.session_state.yte
            Xo = np.array([o["x"] for o in own_lab5]) if own_lab5 else np.zeros((0, N))
            yo = np.array([o["label"] for o in own_lab5])
            if mode5 == "Sampel unggahan berlabel":
                Xev, yev = Xo, yo
            elif mode5 == "Gabungan":
                Xev, yev = np.vstack([Xte, Xo]), np.concatenate([yte, yo])
            else:
                Xev, yev = Xte, yte
            res, cms = [], {}
            for k in sel:
                for s in sorted(snrs, reverse=True):
                    p = m.predict(feats(Xev, s, k, 7))
                    res.append({"noise": k, "SNR": s, "akurasi": accuracy_score(yev, p)})
                    cms[(k, s)] = confusion_matrix(yev, p, labels=m.classes_)
            st.session_state.rob, st.session_state.cms = pd.DataFrame(res), cms
            st.session_state.rob_info = f"{mode5} (n = {len(yev)} sampel)"
            log_hist(aksi="robustness", detail=f"{len(sel)} noise x {len(snrs)} SNR", akurasi=round(pd.DataFrame(res).akurasi.mean(), 4))
        if "rob" in st.session_state:
            df = st.session_state.rob
            st.caption(f"Data evaluasi: {st.session_state.get('rob_info', '')}")
            fig, ax = plt.subplots(figsize=(8, 4))
            for k, g in df.groupby("noise"):
                ax.plot(g.SNR, g.akurasi, marker="o", label=k)
            ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Akurasi"); ax.grid(alpha=.3); ax.legend(); ax.set_title("Akurasi vs SNR")
            st.pyplot(fig)
            st.dataframe(df.pivot(index="SNR", columns="noise", values="akurasi").sort_index(ascending=False).round(3))
            ck, cs = st.columns(2)
            kk = ck.selectbox("Confusion matrix: noise", sorted(df.noise.unique()))
            ss = cs.selectbox("SNR", sorted(df.SNR.unique(), reverse=True))
            cm = st.session_state.cms[(kk, ss)]; cl = st.session_state.model.classes_
            fig, ax = plt.subplots(figsize=(6, 5)); ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(cl)), cl, rotation=45); ax.set_yticks(range(len(cl)), cl)
            for a in range(len(cl)):
                for b in range(len(cl)): ax.text(b, a, cm[a, b], ha="center", va="center", fontsize=7)
            ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); st.pyplot(fig)

# ---- 6 Histori & laporan
with t6:
    h = pd.DataFrame(st.session_state.get("hist", []))
    if len(h):
        st.dataframe(h)
    else:
        st.info("Belum ada histori.")
    cfg = st.session_state.get("cfg")
    if cfg:
        rep = ["# Laporan Robustness Pengenal Kata", f"Tanggal: {datetime.datetime.now():%Y-%m-%d %H:%M}",
               f"\n## Konfigurasi\n{cfg}\nKelas: {', '.join(st.session_state.classes)}",
               "\n## Metode\nSampling 16 kHz; pre-emphasis; framing + Hamming; FFT; filterbank mel (26); log; DCT-II -> 13 MFCC; "
               f"fitur = {cfg.get('fitur', 'Dasar')}; kata dipusatkan di jendela 1 s; SVM; noise dengan SNR = 10 log10(Ps/Pn)."]
        if "cmp" in st.session_state:
            rep.append("\n## Perbandingan kernel x C\n" + st.session_state["cmp"].to_markdown(index=False))
        if "cmpf" in st.session_state:
            rep.append("\n## Perbandingan fitur dasar vs lanjutan\n" + st.session_state["cmpf"].to_markdown(index=False))
        if "rob" in st.session_state:
            rep.append("\n## Akurasi vs SNR\n" + st.session_state.rob.pivot(index="SNR", columns="noise", values="akurasi").round(3).to_markdown())
        rep.append("\n## Catatan\nPrototipe indikatif, bukan sertifikasi alat. Hasil bergantung pada subset kelas dan jumlah data.")
        st.download_button("Unduh laporan (.md)", "\n".join(rep), "laporan.md")
    if len(h):
        st.download_button("Unduh histori (.csv)", h.to_csv(index=False), "histori.csv")
