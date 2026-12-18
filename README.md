# AI Bet Analyzer Advanced — Android Termux

Fitur: screenshot OCR via OpenRouter Vision; verifikasi OCR; input statistik dan xG; Poisson/Dixon-Coles eksperimental; 1X2, O/U, BTTS, skor, Asian Handicap quarter-line; odds break-even; riwayat SQLite; ekspor JSON/CSV; backtesting CSV dengan accuracy dan Brier score.

Batasan: ini alat riset probabilitas, bukan jaminan hasil. Formula rata-rata gol adalah pendekatan kasar, bukan xG provider atau model terlatih. Belum ada live stats, lineup, cedera, cuaca, koreksi vig, kalibrasi atau model ML. Verifikasi OCR. OpenRouter bisa berbayar.

## Instalasi
```bash
pkg update && pkg upgrade -y
pkg install python -y
termux-setup-storage
mkdir -p ~/ai-bet-analyzer
cd ~/ai-bet-analyzer
```
Simpan ZIP di folder Download, lalu:
```bash
cp ~/storage/downloads/ai_bet_analyzer_full.zip .
unzip -o ai_bet_analyzer_full.zip
cd ai_bet_analyzer_full
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```
Buka http://127.0.0.1:8501 di Android.

## OpenRouter
Buat key di https://openrouter.ai/keys. Masukkan di sidebar. Default model openai/gpt-4o-mini; pastikan vision input didukung dan tersedia. Jangan bagikan key. Cek harga API.

## Pengujian
1. Jalankan app dan pastikan 5 tab tampil.
2. Upload screenshot dan uji OCR. Cocokkan tim/odds/line dengan gambar.
3. Masukkan xG manual 1.35 dan 1.05; 1X2 harus berjumlah sekitar 100%.
4. Uji AH -0.25, 0, +0.5; win/push/lose sekitar 100%.
5. Simpan analisis, cek History, ekspor JSON/CSV.
6. Unduh template backtest, isi data historis dan upload.
