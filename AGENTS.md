# AGENTS.md — saham-analyzer-python

Panduan wajib untuk semua AI agent (Jules, Claude Code, Copilot) yang bekerja di repo ini.
Baca file ini sebelum membuat atau mengubah kode apa pun.

---

## 1. Tujuan Proyek

Repo ini **bukan** proyek "prediksi harga saham".

Tujuannya: membangun **sistem scoring + backtest yang jujur** untuk saham IDX, dengan
pertanyaan inti yang bersifat klasifikasi biner:

> Diberikan fitur X pada tanggal T, apakah sinyal ini akan menyentuh Take Profit
> dalam N hari bursa sebelum menyentuh Stop Loss?

Output akhir adalah **skor probabilitas + laporan backtest**, bukan prediksi harga.

### Yang DILARANG dibuat kecuali diminta eksplisit
- Model prediksi harga (LSTM, GRU, Prophet, ARIMA untuk forecasting harga)
- Klaim akurasi tanpa backtest walk-forward
- Metrik "accuracy" sebagai metrik utama (data ini imbalanced — gunakan precision/recall)
- Auto-trading, order execution, atau koneksi ke broker API

---

## 2. Konvensi Data

### Ticker
- Format internal: **kode 4 huruf uppercase** tanpa suffix — `BBCA`, `GOTO`, `SRSN`
- Format untuk yfinance: tambahkan `.JK` → `BBCA.JK`
- Konversi hanya di layer `data/`, tidak boleh bocor ke layer lain

### Timezone
- Semua timestamp internal: **Asia/Jakarta (WIB, UTC+7)**
- Simpan sebagai `pd.Timestamp` tz-aware, jangan naive
- Jam bursa IDX: Sesi I 09:00–12:00, Sesi II 13:30–15:50 WIB (Jumat 09:00–11:30, 14:00–15:50)

### Kolom OHLCV (nama baku, lowercase)
```
date | open | high | low | close | volume | value | frequency
```
- `value` = nilai transaksi dalam Rupiah (bukan USD)
- Index DataFrame = `date`, tz-aware WIB, sorted ascending, unik
- Harga dalam Rupiah penuh (bukan sen, bukan ribuan)

### Kondisi khusus IDX yang WAJIB ditangani
- **Suspend**: volume = 0, harga flat. Jangan diperlakukan sebagai data valid.
- **Delisting**: seri berhenti mendadak. Backtest harus exit posisi, bukan crash.
- **Auto Rejection (ARA/ARB)**: batas ±20%/±25%/±35% tergantung rentang harga.
  Entry di harga ARA sering tidak realistis — beri flag `ara_hit` / `arb_hit`.
- **Stock split / reverse split**: gunakan harga adjusted, dan catat di log.
- **Libur bursa**: jangan asumsikan Senin–Jumat selalu trading day. Gunakan
  kalender dari data aktual, bukan `pd.bdate_range`.
- **Saham tidak likuid**: banyak indikator (Stochastic, RSI) menghasilkan NaN/inf
  saat range = 0. Wajib guard, jangan biarkan NaN merambat.

---

## 3. Aturan Anti Look-Ahead Bias (PALING KRITIS)

Ini aturan yang paling sering dilanggar dan paling merusak hasil.

1. **Fitur pada bar `t` hanya boleh menggunakan data sampai `close[t]`.**
   Tidak ada akses ke `open[t+1]`, `high[t+1]`, atau apa pun setelahnya.

2. **Entry paling cepat di `open[t+1]`.** Sinyal muncul di close bar `t`,
   eksekusi di bar berikutnya. Tidak ada entry di `close[t]` yang sama.

3. **Dilarang total:**
   - `.shift(-n)` pada feature (hanya boleh untuk membuat *label*)
   - `fillna(method='bfill')` pada kolom harga atau fitur
   - `.rolling(...).mean()` lalu di-center (`center=True`)
   - Normalisasi/scaling menggunakan statistik seluruh dataset
     (mean/std harus dihitung dari training window saja)
   - Menghitung indikator di seluruh seri lalu membelah train/test

4. **Setiap fungsi feature wajib punya unit test look-ahead:**
   Hitung fitur pada seri penuh, lalu hitung ulang pada seri yang dipotong di `t`.
   Nilai pada indeks `t` harus **identik**. Kalau beda → ada look-ahead.

```python
def test_no_lookahead(feature_fn, df):
    full = feature_fn(df)
    for t in [len(df)//2, len(df)-10, len(df)-1]:
        truncated = feature_fn(df.iloc[:t+1])
        assert np.isclose(full.iloc[t], truncated.iloc[t], equal_nan=True), \
            f"Look-ahead terdeteksi di index {t}"
```

---

## 4. Aturan Backtest

- **Walk-forward wajib.** Single train/test split ditolak.
  Default: train 24 bulan → test 3 bulan → geser 3 bulan (rolling).
- **Biaya transaksi wajib disertakan**, jangan pernah nol:
  - Fee beli: **0.15%**
  - Fee jual: **0.25%** (sudah termasuk PPh final 0.1%)
  - Slippage default: **0.5%** (naikkan jadi 1.5% untuk saham dengan
    rata-rata nilai transaksi < Rp1 miliar/hari)
- **Likuiditas cap**: posisi maksimal 10% dari rata-rata volume 20 hari.
  Kalau melebihi, kecilkan size — bukan diabaikan.
- **Baseline wajib dilaporkan** di setiap hasil backtest:
  1. Buy & hold IHSG pada periode yang sama
  2. Random entry dengan jumlah trade yang sama
  3. Rule-based baseline (lihat bagian 5)

  Model yang tidak mengalahkan ketiganya **dinyatakan gagal**, bukan
  "perlu tuning lebih lanjut".

### Metrik yang dilaporkan
Wajib: win rate, precision, jumlah trade, avg return per trade,
max drawdown, profit factor, Sharpe.
Dilarang sebagai metrik utama: accuracy, R², MSE harga.

---

## 5. Baseline Rule-Based (dari data empiris)

Baseline ini berasal dari analisis 504 sinyal riil yang sudah selesai.
Model ML **harus** dibandingkan dengan ini.

Predictor yang terbukti punya hubungan dengan win rate:
- Jarak Take Profit ≥ 5–6%
- Harga entry di bawah Rp200
- RSI(14) di rentang 50–60
- Pola bullish engulfing pada bar sinyal

Temuan negatif yang penting (jangan diulangi):
- **Confidence Score dari sumber sinyal tidak punya hubungan monotonik
  dengan win rate.** Jangan jadikan fitur utama tanpa validasi ulang.

---

## 6. Struktur Repo

```
saham-analyzer-python/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── config/
│   └── default.yaml        # parameter, biaya, universe saham
├── data/
│   ├── fetcher.py          # ambil data, cache parquet
│   ├── calendar.py         # trading day IDX
│   └── validate.py         # cek suspend, gap, duplikat
├── features/
│   ├── base.py             # ABC: setiap fitur subclass ini
│   ├── momentum.py         # RSI, Stochastic
│   ├── relative_strength.py# RS vs IHSG, RRG quadrant
│   ├── trend.py            # UT Bot state, MA structure
│   └── candlestick.py      # engulfing, dsb
├── labeling/
│   └── triple_barrier.py   # label TP/SL/timeout
├── scoring/
│   └── model.py            # gabung fitur → skor 0-100
├── backtest/
│   ├── engine.py
│   ├── costs.py
│   └── walkforward.py
├── reports/
│   └── generate.py
└── tests/
```

**Satu file = satu tanggung jawab.** Kalau file lewat 300 baris, pecah.

---

## 7. Konvensi Kode

- Python **3.11+**
- Wajib **type hints** di semua fungsi publik
- Docstring format **Google style**, isinya menjelaskan *asumsi data*,
  bukan hanya parameter
- Format: `ruff format` · Lint: `ruff check` · Type: `mypy --strict` pada
  `features/` dan `backtest/`
- Dependency inti: `pandas`, `numpy`, `pyarrow`, `pyyaml`, `pytest`.
  Tambahan butuh justifikasi di deskripsi PR.
- **Tidak ada hardcoded angka** di kode logika. Semua parameter masuk
  `config/default.yaml`.
- Semua fungsi feature: input `pd.DataFrame` → output `pd.Series` dengan
  index identik dengan input. Tidak boleh mengubah DataFrame input (no mutation).

---

## 8. Testing

- Setiap modul di `features/` wajib punya:
  1. Test nilai benar pada data sintetis kecil (bukan data pasar)
  2. Test look-ahead (lihat bagian 3)
  3. Test edge case: seri konstan, volume 0, NaN, data < periode indikator
- `pytest` harus hijau sebelum PR dibuka
- Test tidak boleh bergantung pada koneksi internet — gunakan fixture parquet
  di `tests/fixtures/`

---

## 9. Aturan Pull Request

- **Satu task = satu PR.** Jangan menggabungkan beberapa task.
- Deskripsi PR wajib memuat:
  - Apa yang dibuat
  - **Asumsi yang diambil** (paling penting)
  - Keterbatasan yang diketahui
  - Cara verifikasi manual
- Jangan menyentuh file di luar scope task
- Jangan mengubah `AGENTS.md` kecuali diminta eksplisit
- Kalau spesifikasi task ambigu: **tulis asumsimu di deskripsi PR dan lanjutkan
  dengan pilihan paling konservatif.** Jangan diam, jangan mengarang fitur baru.

---

## 10. Filosofi

Repo ini dibangun untuk **membuktikan sebuah ide salah secepat mungkin**,
bukan untuk membuat grafik equity curve yang indah.

Hasil backtest yang jelek dan jujur jauh lebih berharga daripada hasil
bagus yang overfit. Kalau sebuah fitur tidak menambah nilai di luar sample,
hapus fiturnya — jangan tuning parameternya sampai kelihatan bagus.
