import tarfile, shutil, urllib.request, zipfile
os.chdir(os.path.dirname(os.path.abspath(__file__)))

DATA_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
DEFAULT_CLASSES = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]


@st.cache_resource(show_spinner=False)
def ensure_data(url=DATA_URL, per_class=100):
    if os.path.isdir("dataset_mini") and os.listdir("dataset_mini"):
        return "ada"
    if os.path.exists("dataset_mini.zip"):
        zipfile.ZipFile("dataset_mini.zip").extractall(".")
        return "zip"
    tmp, cnt = "dataset_mini_tmp", {c: 0 for c in DEFAULT_CLASSES}
    shutil.rmtree(tmp, ignore_errors=True)
    with urllib.request.urlopen(url, timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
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
    os.rename(tmp, "dataset_mini")
    return "unduh"


if not os.path.isdir("dataset_mini"):
    try:
        with st.spinner("Menyiapkan dataset (hanya pertama kali, 1-3 menit)..."):
            ensure_data()
    except Exception as e:
        st.error(f"Gagal menyiapkan dataset otomatis: {e}")
