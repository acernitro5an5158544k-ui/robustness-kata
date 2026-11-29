# Analisis Robustness Pengenal Kata pada Noise Elektronika
Matematika 3 - D4 Teknik Elektronika. Pipeline: WAV -> validasi/resampling 16 kHz -> pre-emphasis, framing, Hamming -> FFT -> filterbank mel -> log -> DCT (MFCC) -> SVM -> evaluasi akurasi vs SNR.

## Isi folder
| File | Fungsi |
|---|---|
| `app.py` | Dashboard Streamlit |
| `requirements.txt` | Daftar library |
| `download_dataset.py` | Unduh Speech Commands v0.02 dan ekstrak kelas terpilih |
| `setup.bat` / `setup.sh` | Setup otomatis (venv + library + dataset) |
| `run.bat` / `run.sh` | Menjalankan dashboard |
| `.streamlit/config.toml` | Konfigurasi (batas unggah 50 MB) |

## Cara cepat (Windows)
1. Instal Python 3.9+ (centang "Add Python to PATH").
2. Klik dua kali `setup.bat` (sekali saja; butuh internet, unduhan ~2,3 GB).
3. Klik dua kali `run.bat`. Browser terbuka di http://localhost:8501.

## Cara manual (Windows/Mac/Linux)
```
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python download_dataset.py       # atau: python download_dataset.py yes no stop
streamlit run app.py
```

## Struktur data yang benar
```
speech_commands_v0.02/
  yes/*.wav
  no/*.wav
  ...
  kata_sendiri/*.wav    <- rekaman mandiri (opsional, 1 detik, WAV)
```
Di sidebar, isi "Folder Speech Commands" dengan `speech_commands_v0.02`.

## Alur penggunaan
1. Pilih kelas + jumlah klip per kelas (mulai 100).
2. Tab Sinyal & Fitur: amati waveform, spektrum, spektrogram, MFCC.
3. Tab Latih Model: latih SVM, lalu jalankan perbandingan kernel x C.
4. Tab Robustness: akurasi vs SNR untuk 4 jenis noise + confusion matrix.
5. Tab Histori & Laporan: unduh laporan (.md) dan histori (.csv).
Coba juga opsi "Training multi-kondisi" dan bandingkan ketahanannya.

## Konsep Matematika 3
Sampling/resampling, FFT/DFT + windowing, filterbank mel, DCT, fitur statistik, klasifikasi SVM, evaluasi (akurasi, confusion matrix), SNR = 10 log10(Ps/Pn).

## Catatan metodologis
- Cek lisensi Speech Commands (CC-BY 4.0) dan pastikan kelas target tersedia; tambah rekaman sendiri bila perlu.
- Label hanya dipakai untuk pelatihan/evaluasi; input utama tetap sinyal suara.
- Hasil adalah prototipe indikatif, bukan sertifikasi alat.

## Masalah umum
- Daftar kelas kosong: path folder salah / ada folder ganda.
- `ModuleNotFoundError`: venv belum aktif atau `pip install` belum dijalankan.
- Lambat: kurangi klip per kelas, jenis noise, atau level SNR.
- Port dipakai: `streamlit run app.py --server.port 8502`.
