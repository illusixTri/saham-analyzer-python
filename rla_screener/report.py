import pandas as pd
from tabulate import tabulate
from datetime import datetime
import pytz
import os

def generate_report(results: pd.DataFrame, idx_ok: bool, ihsg_info: str, signal_date: pd.Timestamp, total_universe: int):
    """
    Mencetak tabel hasil screener dan menyimpannya ke CSV.
    """
    now = datetime.now(pytz.timezone('Asia/Jakarta'))
    today_str = now.strftime("%Y-%m-%d")
    out_dir = "rla_screener/output"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"screener_{today_str}.csv")

    # Simpan mentah ke CSV
    if not results.empty:
        results.to_csv(out_path, index=False)

    # ---------------- Header ----------------
    print("=" * 60)
    print("RLA HYBRID SCREENER")
    print(f"Tanggal run      : {now.strftime('%Y-%m-%d %H:%M WIB')}")
    print(f"Bar sinyal       : {signal_date.strftime('%Y-%m-%d')} (iloc[-2])")
    print(f"IHSG             : {ihsg_info} -> {'PASAR OK' if idx_ok else 'PASAR TURUN'}")
    print(f"Universe         : {total_universe} ticker")

    valid_data_count = len(results[results['gagal_di'] != 99]) if not results.empty else 0
    passed_count = len(results[results['gagal_di'] == 0]) if not results.empty else 0
    print(f"Data valid       : {valid_data_count} ticker")
    print(f"Lolos BUY        : {passed_count} ticker")
    print("=" * 60)

    if not idx_ok:
        print("\n=== PASAR TURUN (IHSG < MA20) — TIDAK ADA BUY VALID HARI INI ===\n")

    if results.empty:
        print("Tidak ada data.")
        return

    # Mapping alasan
    reason_map = {
        0: 'LOLOS',
        1: 'Pasar turun',
        2: 'UT belum hijau',
        3: 'RS50 < 0',
        4: 'Volume kurang',
        5: 'Likuiditas kurang',
        6: 'Sudah telat',
        7: 'Saham tidur',
        8: 'Invalid Risk',
        99: 'Data tidak cukup'
    }

    results['alasan'] = results['gagal_di'].map(reason_map)

    # ---------------- Tabel A: Lolos ----------------
    passed = results[results['gagal_di'] == 0].copy()
    if not passed.empty:
        passed = passed.sort_values(by='rs50', ascending=False)
        passed['Likuid(M)'] = passed['likuiditas'] / 1_000_000_000

        display_a = passed[['ticker', 'close', 'rs50', 'roc20', 'Likuid(M)', 'entry', 'sl', 'tp1', 'tp2', 'r_pct']].copy()
        # Formatting
        display_a['rs50'] = display_a['rs50'].apply(lambda x: f"{x:.2f}")
        display_a['roc20'] = display_a['roc20'].apply(lambda x: f"{x:.2f}%")
        display_a['Likuid(M)'] = display_a['Likuid(M)'].apply(lambda x: f"{x:.1f}")
        display_a['entry'] = display_a['entry'].apply(lambda x: f"{x:.0f}")
        display_a['sl'] = display_a['sl'].apply(lambda x: f"{x:.0f}")
        display_a['tp1'] = display_a['tp1'].apply(lambda x: f"{x:.0f}")
        display_a['tp2'] = display_a['tp2'].apply(lambda x: f"{x:.0f}")
        display_a['r_pct'] = display_a['r_pct'].apply(lambda x: f"{x:.2f}%")

        display_a.insert(0, 'No', range(1, len(display_a) + 1))

        print("\n[ Tabel A — Saham LOLOS ]")
        print(tabulate(display_a, headers='keys', tablefmt='psql', showindex=False))
    else:
        print("\n[ Tabel A — Saham LOLOS ]")
        print("Tidak ada saham yang lolos filter.")

    # ---------------- Tabel C: Near Miss ----------------
    # Near miss = gagal_di == 1 (karena pasar turun) atau gagal_di di salah satu kondisi terakhir
    near_miss = results[(results['gagal_di'] > 0) & (results['gagal_di'] < 99)].copy()
    if not near_miss.empty:
        near_miss = near_miss.sort_values(by='rs50', ascending=False).head(15)
        display_c = near_miss[['ticker', 'alasan', 'close', 'rs50', 'roc20']].copy()
        display_c['rs50'] = display_c['rs50'].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A")
        display_c['roc20'] = display_c['roc20'].apply(lambda x: f"{x:.2f}%" if pd.notnull(x) else "N/A")
        print("\n[ Tabel C — Near Miss (Kandidat Watchlist) ]")
        print(tabulate(display_c, headers='keys', tablefmt='psql', showindex=False))

    # ---------------- Tabel B: Ringkasan Kegagalan ----------------
    summary = results['alasan'].value_counts().reset_index()
    summary.columns = ['Alasan Gagal', 'Jumlah Saham']
    print("\n[ Tabel B — Ringkasan Kegagalan ]")
    print(tabulate(summary, headers='keys', tablefmt='psql', showindex=False))

    print(f"\nReport saved to: {out_path}")
