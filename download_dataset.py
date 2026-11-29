"""Unduh Speech Commands v0.02 dan ekstrak hanya kelas yang dipilih.
Pakai:  python download_dataset.py                 (10 kelas default)
        python download_dataset.py yes no stop     (kelas pilihan)
        python download_dataset.py --all           (semua kelas, ~2.3 GB terekstrak)
"""
import sys, os, tarfile, urllib.request

URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
OUT = "speech_commands_v0.02"
DEFAULT = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
args = sys.argv[1:]
want = None if "--all" in args else (args or DEFAULT)
tgz = "speech_commands_v0.02.tar.gz"

if not os.path.exists(tgz):
    def prog(b, bs, total):
        print(f"\rMengunduh... {min(b * bs, total) / 1e6:.0f}/{total / 1e6:.0f} MB", end="")
    urllib.request.urlretrieve(URL, tgz, prog); print()

os.makedirs(OUT, exist_ok=True)
n = 0
with tarfile.open(tgz, "r:gz") as t:
    for m in t:
        top = m.name.lstrip("./").split("/")[0]
        if m.isfile() and m.name.endswith(".wav") and (want is None or top in want):
            t.extract(m, OUT); n += 1
print(f"Selesai: {n} file diekstrak ke '{OUT}/'. Kelas:", sorted(os.listdir(OUT)))
