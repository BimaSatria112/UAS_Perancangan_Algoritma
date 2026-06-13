# ============================================================
#  PREDIKSI PERTUMBUHAN BAYI KOTA PADANG 2026-2030
#  Algoritma: Regresi Linear | WMA | Exponential Smoothing
#  Oleh    : Bima Satria (24343052)
#  Dosen   : Yulia Fatmi, S.Kom., M.Kom.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
#  KONFIGURASI VISUAL
# ─────────────────────────────────────────
COLORS = {
    "aktual":    "#2563EB",   # biru tua
    "rl":        "#DC2626",   # merah
    "wma":       "#16A34A",   # hijau
    "es":        "#D97706",   # oranye
    "hist_bg":   "#EFF6FF",
    "pred_bg":   "#FFF7ED",
    "grid":      "#E5E7EB",
    "text":      "#1F2937",
}
TAHUN_HIST  = [2020, 2021, 2022, 2023, 2024, 2025]
TAHUN_PRED  = [2026, 2027, 2028, 2029, 2030]
TAHUN_ALL   = TAHUN_HIST + TAHUN_PRED
X_HIST      = np.array([1, 2, 3, 4, 5, 6])
X_PRED      = np.array([7, 8, 9, 10, 11])
X_ALL       = np.concatenate([X_HIST, X_PRED])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.color": COLORS["grid"],
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})

# ─────────────────────────────────────────
#  1. BACA DATA
# ─────────────────────────────────────────
print("=" * 60)
print("  PREDIKSI PERTUMBUHAN BAYI KOTA PADANG 2026-2030")
print("=" * 60)

df_raw = pd.read_excel(
    "Dataset_Pertumbuhan_Bayi_Padang_2020-2025__1_.xlsx",
    sheet_name=0, header=1, skiprows=[0, 1]
)
df_raw.columns = [
    "ID_Bayi", "Tahun", "Bulan_Lahir", "Kelurahan",
    "JK", "Usia", "BB", "TB", "LK", "ZScore", "Status_Gizi", "Stunting"
]
df_raw = df_raw.dropna(subset=["Tahun"]).copy()
df_raw["Tahun"]   = df_raw["Tahun"].astype(int)
df_raw["BB"]      = pd.to_numeric(df_raw["BB"], errors="coerce")
df_raw["TB"]      = pd.to_numeric(df_raw["TB"], errors="coerce")
df_raw["Stunting"]= df_raw["Stunting"].astype(str).str.strip()

# Ringkasan per tahun
ringkasan = df_raw.groupby("Tahun").agg(
    Jml_Data   = ("ID_Bayi", "count"),
    Rata_BB    = ("BB", "mean"),
    Rata_TB    = ("TB", "mean"),
    Jml_Stunting = ("Stunting", lambda x: (x == "Ya").sum()),
).reset_index()
ringkasan["Prev_Stunting"] = (ringkasan["Jml_Stunting"] / ringkasan["Jml_Data"] * 100).round(2)
ringkasan["Rata_BB"] = ringkasan["Rata_BB"].round(3)
ringkasan["Rata_TB"] = ringkasan["Rata_TB"].round(3)

print("\n[INFO] Dataset berhasil dimuat.")
print(f"       Total rekam data : {len(df_raw)}")
print(f"       Periode          : {df_raw['Tahun'].min()} – {df_raw['Tahun'].max()}")

print("\n─── Ringkasan Statistik per Tahun ──────────────────────")
print(ringkasan.to_string(index=False))

# Array data historis
Y_BB  = ringkasan["Rata_BB"].values
Y_TB  = ringkasan["Rata_TB"].values
Y_ST  = ringkasan["Prev_Stunting"].values

VARIABEL = [
    ("Berat Badan",        Y_BB,  "kg",  "BB"),
    ("Tinggi Badan",       Y_TB,  "cm",  "TB"),
    ("Prevalensi Stunting",Y_ST,  "%",   "ST"),
]

# ─────────────────────────────────────────
#  FUNGSI BANTU METRIK
# ─────────────────────────────────────────
def hitung_metrik(aktual, prediksi, label=""):
    rmse = np.sqrt(mean_squared_error(aktual, prediksi))
    mae  = mean_absolute_error(aktual, prediksi)
    if label:
        print(f"  RMSE = {rmse:.4f}  |  MAE = {mae:.4f}")
    return rmse, mae

# ─────────────────────────────────────────
#  ALGORITMA 1 : REGRESI LINEAR
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  ALGORITMA 1 : REGRESI LINEAR (Scikit-Learn OLS)")
print("=" * 60)

rl_results = {}   # simpan hasil tiap variabel

for nama, Y, satuan, kode in VARIABEL:
    print(f"\n── {nama} ──")
    model = LinearRegression()
    model.fit(X_HIST.reshape(-1, 1), Y)
    a, b = model.intercept_, model.coef_[0]
    print(f"  Persamaan : Y = {a:.4f} + ({b:.4f}) * X")

    yhat_hist = model.predict(X_HIST.reshape(-1, 1))
    yhat_pred = model.predict(X_PRED.reshape(-1, 1))
    rmse, mae = hitung_metrik(Y, yhat_hist)

    # Tabel in-sample
    df_in = pd.DataFrame({
        "t(X)": X_HIST, "Tahun": TAHUN_HIST,
        f"Y Aktual ({satuan})": np.round(Y, 4),
        f"Y-hat ({satuan})":    np.round(yhat_hist, 4),
        "Selisih (e)":          np.round(Y - yhat_hist, 4),
        "e²":                   np.round((Y - yhat_hist)**2, 4),
    })
    print(df_in.to_string(index=False))

    # Tabel out-sample
    df_out = pd.DataFrame({
        "X": X_PRED, "Tahun": TAHUN_PRED,
        f"Prediksi ({satuan})": np.round(yhat_pred, 4),
    })
    print(f"\n  Prediksi {nama} 2026-2030:")
    print(df_out.to_string(index=False))

    rl_results[kode] = {
        "a": a, "b": b, "rmse": rmse, "mae": mae,
        "yhat_hist": yhat_hist, "yhat_pred": yhat_pred,
        "Y": Y, "nama": nama, "satuan": satuan,
    }

# ── Visualisasi Regresi Linear ─────────────────────────────
print("\n[INFO] Membuat visualisasi Regresi Linear...")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Algoritma 1: Regresi Linear\nPrediksi Pertumbuhan Bayi Kota Padang 2020–2030",
             fontsize=14, fontweight="bold", y=1.01)

for idx, (nama, Y, satuan, kode) in enumerate(VARIABEL):
    r = rl_results[kode]
    ax = axes[0, idx]

    # Grafik tren aktual vs prediksi
    ax.axvspan(2025.5, 2030.5, alpha=0.08, color=COLORS["rl"], label="_nolegend_")
    ax.plot(TAHUN_HIST, Y, "o-", color=COLORS["aktual"], lw=2,
            ms=7, label="Data Aktual", zorder=3)
    ax.plot(TAHUN_HIST, r["yhat_hist"], "s--", color=COLORS["rl"],
            lw=1.5, ms=5, alpha=0.8, label="Fit In-Sample")
    ax.plot(TAHUN_PRED, r["yhat_pred"], "^--", color=COLORS["rl"],
            lw=2, ms=7, label="Prediksi 2026–2030")
    ax.plot(TAHUN_ALL, np.concatenate([r["yhat_hist"], r["yhat_pred"]]),
            "-", color=COLORS["rl"], lw=1, alpha=0.3)

    for xi, yi in zip(TAHUN_PRED, r["yhat_pred"]):
        ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=7.5, color=COLORS["rl"])
    for xi, yi in zip(TAHUN_HIST, Y):
        ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=7.5, color=COLORS["aktual"])

    ax.set_title(f"{nama} ({satuan})")
    ax.set_xlabel("Tahun"); ax.set_ylabel(f"Nilai ({satuan})")
    ax.set_xticks(TAHUN_ALL); ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)

    # Scatter plot + residual (baris bawah)
    ax2 = axes[1, idx]
    ax2.scatter(X_HIST, Y, color=COLORS["aktual"], zorder=4, s=60, label="Aktual")
    x_line = np.linspace(0.5, 11.5, 200)
    ax2.plot(x_line, r["a"] + r["b"] * x_line, "-", color=COLORS["rl"],
             lw=2, label=f"Y = {r['a']:.3f} + ({r['b']:.3f})X")
    for xi, yi, yh in zip(X_HIST, Y, r["yhat_hist"]):
        ax2.plot([xi, xi], [yi, yh], "--", color="grey", lw=1, alpha=0.7)
    ax2.scatter(X_PRED, r["yhat_pred"], marker="^", color=COLORS["rl"],
                zorder=4, s=60, label="Prediksi")

    info = f"RMSE={r['rmse']:.3f}\nMAE={r['mae']:.3f}"
    ax2.text(0.03, 0.97, info, transform=ax2.transAxes, fontsize=8,
             va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax2.set_title(f"Scatter + Garis Regresi — {nama}")
    ax2.set_xlabel("t (X)"); ax2.set_ylabel(f"Nilai ({satuan})")
    ax2.legend(fontsize=8)

plt.tight_layout()
plt.savefig("visualisasi_regresi_linear.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Tersimpan: visualisasi_regresi_linear.png")

# ─────────────────────────────────────────
#  ALGORITMA 2 : WEIGHTED MOVING AVERAGE
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  ALGORITMA 2 : WEIGHTED MOVING AVERAGE (WMA)")
print("  Window=3, Bobot=[1,2,3], Total Bobot=6")
print("=" * 60)

BOBOT = np.array([1, 2, 3])
W_TOT = BOBOT.sum()   # 6

def wma_predict(history, bobot=BOBOT):
    w = bobot / bobot.sum()
    return np.dot(history[-len(bobot):], w)

wma_results = {}

for nama, Y, satuan, kode in VARIABEL:
    print(f"\n── {nama} ──")

    # In-sample (t=3,4,5 → index 2,3,4)
    in_yhat, in_aktual = [], []
    rows = []
    for i in range(3, len(Y)):
        yp = wma_predict(Y[:i])
        e  = Y[i] - yp
        rows.append({
            "Tahun": TAHUN_HIST[i],
            f"Y Aktual ({satuan})": round(Y[i], 4),
            f"WMA ({satuan})":      round(yp, 4),
            "Selisih (e)":          round(e, 4),
            "e²":                   round(e**2, 4),
        })
        in_yhat.append(yp); in_aktual.append(Y[i])
    df_in = pd.DataFrame(rows)
    print(df_in.to_string(index=False))

    rmse = np.sqrt(mean_squared_error(in_aktual, in_yhat))
    mae  = mean_absolute_error(in_aktual, in_yhat)
    print(f"  RMSE = {rmse:.4f}  |  MAE = {mae:.4f}")

    # Rolling forecast 2026–2030
    history = list(Y)
    pred_out = []
    rows_out = []
    for yr in TAHUN_PRED:
        p = wma_predict(np.array(history))
        pred_out.append(p)
        rows_out.append({
            "Tahun": yr,
            f"Prediksi ({satuan})": round(p, 4),
            "t-3": round(history[-3], 4),
            "t-2": round(history[-2], 4),
            "t-1 (terbaru)": round(history[-1], 4),
        })
        history.append(p)

    print(f"\n  Prediksi Rolling {nama} 2026–2030:")
    print(pd.DataFrame(rows_out).to_string(index=False))

    # Buat array in-sample lengkap (NaN utk 2020-2022)
    yhat_hist_full = np.array([np.nan, np.nan, np.nan] + in_yhat)

    wma_results[kode] = {
        "rmse": rmse, "mae": mae,
        "yhat_hist": yhat_hist_full,
        "yhat_pred": np.array(pred_out),
        "Y": Y, "nama": nama, "satuan": satuan,
    }

# ── Visualisasi WMA ────────────────────────────────────────
print("\n[INFO] Membuat visualisasi WMA...")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Algoritma 2: Weighted Moving Average (WMA)\nPrediksi Pertumbuhan Bayi Kota Padang 2020–2030",
             fontsize=14, fontweight="bold", y=1.01)

for idx, (nama, Y, satuan, kode) in enumerate(VARIABEL):
    r = wma_results[kode]

    # Baris atas: aktual vs WMA in-sample + forecast
    ax = axes[0, idx]
    ax.axvspan(2025.5, 2030.5, alpha=0.08, color=COLORS["wma"])
    ax.plot(TAHUN_HIST, Y, "o-", color=COLORS["aktual"], lw=2, ms=7, label="Aktual", zorder=3)

    # In-sample WMA hanya periode 2023-2025
    t_in = [t for t, v in zip(TAHUN_HIST, r["yhat_hist"]) if not np.isnan(v)]
    v_in = [v for v in r["yhat_hist"] if not np.isnan(v)]
    ax.plot(t_in, v_in, "s--", color=COLORS["wma"], lw=1.5, ms=6,
            label="WMA In-Sample", zorder=3)
    ax.plot(TAHUN_PRED, r["yhat_pred"], "^--", color=COLORS["wma"],
            lw=2, ms=7, label="Forecast 2026–2030")

    for xi, yi in zip(TAHUN_PRED, r["yhat_pred"]):
        ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=7.5, color=COLORS["wma"])

    ax.set_title(f"{nama} ({satuan})")
    ax.set_xlabel("Tahun"); ax.set_ylabel(f"Nilai ({satuan})")
    ax.set_xticks(TAHUN_ALL); ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)

    # Baris bawah: bar chart aktual vs WMA in-sample (2023-2025)
    ax2 = axes[1, idx]
    t_compare = [2023, 2024, 2025]
    y_act = Y[3:]; y_wma = np.array(v_in)
    x_pos = np.arange(len(t_compare))
    w = 0.35
    bars1 = ax2.bar(x_pos - w/2, y_act, w, color=COLORS["aktual"], alpha=0.85, label="Aktual")
    bars2 = ax2.bar(x_pos + w/2, y_wma, w, color=COLORS["wma"], alpha=0.85, label="WMA Prediksi")

    for bar in bars1:
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                 f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                 f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    # Residual
    for xp, ya, yw in zip(x_pos, y_act, y_wma):
        e = ya - yw
        ax2.annotate(f"e={e:+.2f}", xy=(xp, max(ya,yw)+0.5), ha="center",
                     fontsize=7.5, color="grey")

    ax2.set_xticks(x_pos); ax2.set_xticklabels(t_compare)
    info = f"RMSE={r['rmse']:.3f}\nMAE={r['mae']:.3f}"
    ax2.text(0.97, 0.97, info, transform=ax2.transAxes, fontsize=8,
             va="top", ha="right",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax2.set_title(f"Aktual vs WMA In-Sample — {nama}")
    ax2.set_xlabel("Tahun"); ax2.set_ylabel(f"Nilai ({satuan})")
    ax2.legend(fontsize=8)

plt.tight_layout()
plt.savefig("visualisasi_wma.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Tersimpan: visualisasi_wma.png")

# ─────────────────────────────────────────
#  ALGORITMA 3 : EXPONENTIAL SMOOTHING
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  ALGORITMA 3 : EXPONENTIAL SMOOTHING (alpha = 0.3)")
print("=" * 60)

ALPHA = 0.3
es_results = {}

for nama, Y, satuan, kode in VARIABEL:
    print(f"\n── {nama} ──")
    print(f"  Inisialisasi: S_2020 = Y_2020 = {Y[0]:.4f}")

    S = [Y[0]]
    rows = []
    for i in range(1, len(Y)):
        st = ALPHA * Y[i] + (1 - ALPHA) * S[-1]
        S.append(st)
        e  = Y[i] - S[i-1]
        rows.append({
            "Tahun": TAHUN_HIST[i],
            f"Y Aktual ({satuan})": round(Y[i], 4),
            "S_t":                  round(st, 4),
            f"F_(t+1) ({satuan})":  round(S[i-1], 4),
            "e":                    round(e, 4),
            "e²":                   round(e**2, 4),
        })
    df_es = pd.DataFrame(rows)
    print(df_es.to_string(index=False))

    # Metrik (dari periode 2021-2025, F=S_{t-1})
    aktual_es = Y[1:]
    pred_es   = np.array(S[:-1])
    rmse = np.sqrt(mean_squared_error(aktual_es, pred_es))
    mae  = mean_absolute_error(aktual_es, pred_es)
    print(f"  RMSE = {rmse:.4f}  |  MAE = {mae:.4f}")

    S_last = S[-1]
    print(f"  S_2025 = {S_last:.4f}")
    print(f"  Prediksi 2026–2030 (konstan) = {S_last:.4f} {satuan}")

    es_results[kode] = {
        "rmse": rmse, "mae": mae,
        "S": np.array(S),
        "S_last": S_last,
        "yhat_pred": np.full(5, S_last),
        "Y": Y, "nama": nama, "satuan": satuan,
    }

# ── Visualisasi Exponential Smoothing ─────────────────────
print("\n[INFO] Membuat visualisasi Exponential Smoothing...")

# Panel 1: 3 subplot untuk setiap variabel
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Algoritma 3: Exponential Smoothing (α=0.3)\nNilai Aktual, Smoothed, dan Prediksi 2026–2030",
             fontsize=13, fontweight="bold")

for idx, (nama, Y, satuan, kode) in enumerate(VARIABEL):
    r = es_results[kode]
    ax = axes[idx]

    ax.axvspan(2025.5, 2030.5, alpha=0.08, color=COLORS["es"])
    ax.plot(TAHUN_HIST, Y, "o-", color=COLORS["aktual"], lw=2, ms=7, label="Aktual", zorder=3)
    ax.plot(TAHUN_HIST, r["S"], "s--", color=COLORS["es"], lw=2, ms=6, label="Smoothed S_t")
    ax.plot([2025] + TAHUN_PRED,
            [r["S_last"]] + list(r["yhat_pred"]),
            "^--", color=COLORS["rl"], lw=2, ms=7, label=f"Prediksi (={r['S_last']:.3f})")

    ax.axhline(r["S_last"], ls=":", color=COLORS["rl"], lw=1.2, alpha=0.6)
    ax.annotate(f"S_2025 = {r['S_last']:.3f}",
                xy=(2025, r["S_last"]), xytext=(2023.5, r["S_last"]+0.3*(Y.max()-Y.min())*0.25),
                arrowprops=dict(arrowstyle="->", color="grey"),
                fontsize=8, color=COLORS["rl"])

    info = f"RMSE={r['rmse']:.3f}\nMAE={r['mae']:.3f}"
    ax.text(0.03, 0.03, info, transform=ax.transAxes, fontsize=8,
            va="bottom", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax.set_title(f"{nama} ({satuan})")
    ax.set_xlabel("Tahun"); ax.set_ylabel(f"Nilai ({satuan})")
    ax.set_xticks(TAHUN_ALL); ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("visualisasi_es_panel1.png", dpi=150, bbox_inches="tight")
plt.close()

# Panel 2: Perbandingan alpha (0.1, 0.3, 0.5) untuk Berat Badan
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Algoritma 3: Pengaruh Parameter Alpha terhadap Smoothed Values\n(Berat Badan, Tinggi Badan, Prevalensi Stunting)",
             fontsize=13, fontweight="bold")

alpha_vals = [0.1, 0.3, 0.5]
alpha_cols = [COLORS["wma"], COLORS["es"], COLORS["rl"]]

for idx, (nama, Y, satuan, kode) in enumerate(VARIABEL):
    ax = axes[idx]
    ax.plot(TAHUN_HIST, Y, "o-", color=COLORS["aktual"], lw=2.5, ms=8,
            label="Aktual", zorder=4)
    for a_val, a_col in zip(alpha_vals, alpha_cols):
        S_a = [Y[0]]
        for i in range(1, len(Y)):
            S_a.append(a_val * Y[i] + (1 - a_val) * S_a[-1])
        ax.plot(TAHUN_HIST, S_a, "s--", color=a_col, lw=1.8, ms=5,
                alpha=0.85, label=f"α = {a_val}")
    ax.set_title(f"{nama} ({satuan})")
    ax.set_xlabel("Tahun"); ax.set_ylabel(f"Nilai ({satuan})")
    ax.set_xticks(TAHUN_HIST); ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("visualisasi_es_panel2.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Tersimpan: visualisasi_es_panel1.png & visualisasi_es_panel2.png")

# ─────────────────────────────────────────
#  PERBANDINGAN KETIGA ALGORITMA
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  PERBANDINGAN HASIL PREDIKSI KETIGA ALGORITMA (2026-2030)")
print("=" * 60)

for nama, Y, satuan, kode in VARIABEL:
    rl  = rl_results[kode]["yhat_pred"]
    wma = wma_results[kode]["yhat_pred"]
    es  = es_results[kode]["yhat_pred"]
    avg = (rl + wma + es) / 3

    df_comp = pd.DataFrame({
        "Tahun": TAHUN_PRED,
        f"Regresi Linear ({satuan})": np.round(rl, 4),
        f"WMA ({satuan})":             np.round(wma, 4),
        f"Exp. Smoothing ({satuan})":  np.round(es, 4),
        f"Rata-rata ({satuan})":        np.round(avg, 4),
    })
    print(f"\n── {nama} ──")
    print(df_comp.to_string(index=False))

# Tabel RMSE & MAE
print("\n── Perbandingan RMSE ──────────────────────────────")
rmse_rows = []
for nama, Y, satuan, kode in VARIABEL:
    rmse_rows.append({
        "Variabel": nama,
        "Regresi Linear": round(rl_results[kode]["rmse"], 4),
        "WMA":             round(wma_results[kode]["rmse"], 4),
        "Exp. Smoothing":  round(es_results[kode]["rmse"], 4),
    })
df_rmse = pd.DataFrame(rmse_rows)
# Baris rata-rata
df_rmse.loc[len(df_rmse)] = ["Rata-rata RMSE",
    round(df_rmse["Regresi Linear"].mean(), 4),
    round(df_rmse["WMA"].mean(), 4),
    round(df_rmse["Exp. Smoothing"].mean(), 4)]
print(df_rmse.to_string(index=False))

print("\n── Perbandingan MAE ───────────────────────────────")
mae_rows = []
for nama, Y, satuan, kode in VARIABEL:
    mae_rows.append({
        "Variabel": nama,
        "Regresi Linear": round(rl_results[kode]["mae"], 4),
        "WMA":             round(wma_results[kode]["mae"], 4),
        "Exp. Smoothing":  round(es_results[kode]["mae"], 4),
    })
df_mae = pd.DataFrame(mae_rows)
df_mae.loc[len(df_mae)] = ["Rata-rata MAE",
    round(df_mae["Regresi Linear"].mean(), 4),
    round(df_mae["WMA"].mean(), 4),
    round(df_mae["Exp. Smoothing"].mean(), 4)]
print(df_mae.to_string(index=False))

# ── Visualisasi Perbandingan ───────────────────────────────
print("\n[INFO] Membuat visualisasi perbandingan ketiga algoritma...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
fig.suptitle("Perbandingan Prediksi Ketiga Algoritma (2026–2030)\nvs Data Historis (2020–2025)",
             fontsize=13, fontweight="bold")

for idx, (nama, Y, satuan, kode) in enumerate(VARIABEL):
    ax = axes[idx]
    rl  = rl_results[kode]["yhat_pred"]
    wma = wma_results[kode]["yhat_pred"]
    es  = es_results[kode]["yhat_pred"]

    ax.axvspan(2025.5, 2030.5, alpha=0.06, color="grey")
    ax.plot(TAHUN_HIST, Y, "o-", color=COLORS["aktual"], lw=2.5, ms=8,
            label="Aktual", zorder=4)
    ax.plot(TAHUN_PRED, rl,  "^--", color=COLORS["rl"],    lw=2, ms=7, label="Regresi Linear")
    ax.plot(TAHUN_PRED, wma, "s--", color=COLORS["wma"],   lw=2, ms=7, label="WMA")
    ax.plot(TAHUN_PRED, es,  "D--", color=COLORS["es"],    lw=2, ms=7, label="Exp. Smoothing")

    # Garis koneksi
    ax.plot([2025, 2026], [Y[-1], rl[0]],  "-", color=COLORS["rl"],  lw=1, alpha=0.4)
    ax.plot([2025, 2026], [Y[-1], wma[0]], "-", color=COLORS["wma"], lw=1, alpha=0.4)
    ax.plot([2025, 2026], [Y[-1], es[0]],  "-", color=COLORS["es"],  lw=1, alpha=0.4)

    ax.set_title(f"{nama} ({satuan})")
    ax.set_xlabel("Tahun"); ax.set_ylabel(f"Nilai ({satuan})")
    ax.set_xticks(TAHUN_ALL); ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8, loc="best")

plt.tight_layout()
plt.savefig("visualisasi_perbandingan.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Tersimpan: visualisasi_perbandingan.png")

# ── Visualisasi RMSE & MAE (Bar Chart) ────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Evaluasi Akurasi Ketiga Algoritma\nRMSE dan MAE per Variabel",
             fontsize=13, fontweight="bold")

algo_labels = ["Regresi Linear", "WMA", "Exp. Smoothing"]
algo_colors = [COLORS["rl"], COLORS["wma"], COLORS["es"]]
var_labels  = ["Berat Badan", "Tinggi Badan", "Stunting"]

for plot_idx, (df_metric, metric_name) in enumerate([(df_rmse, "RMSE"), (df_mae, "MAE")]):
    ax = axes[plot_idx]
    x_pos = np.arange(len(var_labels))
    w = 0.25
    for ai, (alg, col) in enumerate(zip(algo_labels, algo_colors)):
        vals = df_metric[df_metric["Variabel"] != f"Rata-rata {metric_name}"][alg].values
        bars = ax.bar(x_pos + ai*w - w, vals, w, color=col, alpha=0.85, label=alg)
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x_pos); ax.set_xticklabels(var_labels, fontsize=9)
    ax.set_title(f"Perbandingan {metric_name}")
    ax.set_ylabel(metric_name); ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("visualisasi_evaluasi.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Tersimpan: visualisasi_evaluasi.png")

print("\n" + "=" * 60)
print("  SELESAI — Semua hasil dan visualisasi berhasil dibuat.")
print("  File grafik yang dihasilkan:")
print("    1. visualisasi_regresi_linear.png")
print("    2. visualisasi_wma.png")
print("    3. visualisasi_es_panel1.png")
print("    4. visualisasi_es_panel2.png")
print("    5. visualisasi_perbandingan.png")
print("    6. visualisasi_evaluasi.png")
print("=" * 60)
