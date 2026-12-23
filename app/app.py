"""FXRegime - prototype dashboard (Pertemuan 12).

Jalankan dari folder utama repo:  streamlit run app/app.py
File yang dibutuhkan: eurusd_clean.csv, test.csv, train.csv, fxregime_models.joblib
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

st.set_page_config(page_title="FXRegime", layout="wide")

CLASSES = ["Trending Turun", "Ranging", "Trending Naik"]
COLORS = {"Trending Turun": "#C53030", "Ranging": "#8A94A6", "Trending Naik": "#2F855A"}
HORIZON, K, WARMUP = 5, 0.5, 60

HERE = Path(__file__).resolve().parent
FOLDERS = [HERE.parent / "data" / "processed", HERE.parent / "models", HERE.parent, HERE]


def find(name):
    for folder in FOLDERS:
        if (folder / name).exists():
            return folder / name
    return None


def need(name):
    path = find(name)
    if path is None:
        st.error(f"File {name} tidak ditemukan. Taruh di data/processed/, models/, atau folder utama repo.")
        st.stop()
    return path


def read_csv(name):
    return pd.read_csv(need(name), index_col=0, parse_dates=True)


# Fitur dihitung persis seperti di notebook Pertemuan 10
def rsi(close, n=14):
    delta = close.diff()
    up, down = delta.clip(lower=0), -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_down = down.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + avg_up / avg_down)


def build_features(d):
    c, h, l = d["Close"], d["High"], d["Low"]
    f = pd.DataFrame(index=d.index)
    r = np.log(c).diff()
    f["ret_1"] = r
    f["ret_5"] = np.log(c / c.shift(5))
    f["ret_10"] = np.log(c / c.shift(10))
    f["ret_20"] = np.log(c / c.shift(20))
    f["vol_10"] = r.rolling(10).std()
    f["vol_20"] = r.rolling(20).std()
    f["vol_ratio"] = f["vol_10"] / f["vol_20"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    f["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / c
    f["range_hl"] = (h - l) / c
    sma20, sma50 = c.rolling(20).mean(), c.rolling(50).mean()
    f["dist_sma20"] = c / sma20 - 1
    f["dist_sma50"] = c / sma50 - 1
    f["sma20_sma50"] = sma20 / sma50 - 1
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    f["macd"] = macd / c
    f["macd_hist"] = (macd - signal) / c
    f["rsi_14"] = rsi(c)
    std20 = c.rolling(20).std()
    f["bb_width"] = 4 * std20 / sma20
    f["bb_pos"] = (c - (sma20 - 2 * std20)) / (4 * std20)
    return f


@st.cache_resource
def load_model():
    """Muat model tersimpan. Jika gagal (misalnya beda versi scikit-learn), latih ulang dari train.csv."""
    path = find("fxregime_models.joblib")
    if path is not None:
        try:
            return joblib.load(path)["Random Forest"], "model tersimpan (fxregime_models.joblib)"
        except Exception:
            pass
    train = read_csv("train.csv")
    cols = [c for c in train.columns if c not in ("fwd_ret", "label")]
    rf = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=10,
                                random_state=42, n_jobs=-1)
    rf.fit(train[cols], train["label"])
    return rf, "model dilatih ulang dari train.csv"


@st.cache_data
def load_data():
    clean = read_csv("eurusd_clean.csv")
    features = build_features(clean).iloc[WARMUP:].dropna()
    fwd = np.log(clean["Close"].shift(-HORIZON) / clean["Close"]).reindex(features.index)
    thr = K * features["vol_20"] * np.sqrt(HORIZON)
    actual = pd.Series(np.where(fwd > thr, "Trending Naik",
                       np.where(fwd < -thr, "Trending Turun", "Ranging")),
                       index=features.index, dtype=object).where(fwd.notna())
    return clean, features, actual


model, model_source = load_model()
clean, features, actual = load_data()
test = read_csv("test.csv")
train = read_csv("train.csv")
FEATURES = list(getattr(model, "feature_names_in_", [c for c in test.columns if c not in ("fwd_ret", "label")]))
proba = pd.DataFrame(model.predict_proba(features[FEATURES]), index=features.index, columns=model.classes_)[CLASSES]
pred = proba.idxmax(axis=1)
TEST_START = test.index.min()
ranging_base = (train["label"] == "Ranging").mean()


def persen(x):
    return f"{x * 100:.1f}".replace(".", ",") + "%"


def angka(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def pilih_tanggal(key):
    dates = features.index[features.index >= TEST_START]
    chosen = st.date_input("Tanggal (hanya periode uji, data yang tidak dipakai untuk melatih model)",
                           value=dates.max().date(), min_value=dates.min().date(),
                           max_value=dates.max().date(), key=key)
    day = dates[dates <= pd.Timestamp(chosen)].max()
    if day.date() != chosen:
        st.caption(f"Tidak ada perdagangan pada tanggal itu. Dipakai {day.date()}.")
    return day


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


st.sidebar.title("FXRegime")
st.sidebar.write("Kondisi pasar EUR/USD dari data harian")
page = st.sidebar.radio("Halaman", ["Kondisi pasar", "Ranging atau Trending", "Performa model"])
st.sidebar.warning("Produk edukasi, bukan saran investasi. Model belum mampu memprediksi arah harga.")
st.sidebar.caption(f"Data sampai {clean.index.max().date()}. Sumber model: {model_source}.")

if page == "Kondisi pasar":
    st.title("Kondisi pasar 5 hari ke depan")
    day = pilih_tanggal("d1")
    probs = proba.loc[day]
    top = pred.loc[day]

    left, right = st.columns([2, 1])
    with left:
        window = features.index[features.index <= day][-90:]
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        ax.plot(window, clean.loc[window, "Close"], color="#1B263B", lw=1)
        for cls in CLASSES:
            pts = window[pred.loc[window] == cls]
            ax.scatter(pts, clean.loc[pts, "Close"], s=20, color=COLORS[cls], label=cls, zorder=3)
        ax.set_title("Harga penutupan, 90 hari terakhir (warna titik = perkiraan model)", fontsize=10)
        ax.legend(frameon=False, fontsize=8, ncol=3)
        style_axis(ax)
        fig.autofmt_xdate()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader("Probabilitas per kelas")
        for cls in CLASSES:
            st.write(f"{cls}: {persen(probs[cls])}")
            st.progress(float(probs[cls]))
        st.write(f"Kelas tertinggi: **{top}**")
        if probs.max() < 0.45:
            st.info("Ketiga kelas berdekatan, jadi model tidak yakin.")
        if pd.notna(actual.loc[day]):
            hasil = "cocok" if actual.loc[day] == top else "tidak cocok"
            st.write(f"Yang terjadi sebenarnya: {actual.loc[day]} ({hasil})")
        else:
            st.write("Yang terjadi sebenarnya: belum diketahui, 5 hari ke depan belum ada di data.")

    st.subheader("Nilai indikator pada tanggal ini")
    info = {"ret_5": "Perubahan harga 5 hari", "ret_20": "Perubahan harga 20 hari",
            "vol_10": "Volatilitas 10 hari", "vol_20": "Volatilitas 20 hari",
            "atr_14": "ATR 14 hari (dibagi harga)", "bb_width": "Lebar Bollinger Band",
            "rsi_14": "RSI 14 hari", "dist_sma20": "Jarak harga ke rata-rata 20 hari"}
    row = features.loc[day]
    st.dataframe(pd.DataFrame({"Indikator": list(info.values()),
                               "Nilai": [angka(row[k], 1 if k == "rsi_14" else 4) for k in info]}),
                 hide_index=True)

elif page == "Ranging atau Trending":
    st.title("Pasar akan bergerak sedikit atau banyak?")
    st.write("Ranging berarti harga 5 hari ke depan diperkirakan bergerak kecil. Trending berarti "
             "bergerak besar, ke atas atau ke bawah. Halaman ini tidak menebak arahnya.")
    day = pilih_tanggal("d2")
    p_range = proba.loc[day, "Ranging"]
    a, b, c = st.columns(3)
    a.metric("Probabilitas Ranging", persen(p_range))
    b.metric("Probabilitas Trending", persen(1 - p_range))
    c.metric("Ranging pada data latih", persen(ranging_base))

    window = features.index[features.index <= day][-180:]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(window, proba.loc[window, "Ranging"] * 100, color="#2B6CB0", lw=1.4, label="Probabilitas Ranging")
    ax.axhline(ranging_base * 100, color="#8A94A6", ls="--", lw=1, label="Rata-rata data latih")
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8)
    style_axis(ax)
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

    y = (test["label"] == "Ranging").astype(int)
    auc = roc_auc_score(y, proba.loc[test.index, "Ranging"])
    st.info(f"Pada data uji, AUC untuk Ranging adalah {angka(auc)} (0,5 sama dengan tebakan acak). "
            "Sinyalnya nyata tetapi lemah, jadi anggap angka di atas sebagai petunjuk kasar.")

else:
    st.title("Performa model")
    y = test["label"]
    p = pred.loc[test.index]
    majority = train["label"].mode()[0]
    base = np.repeat(majority, len(y))
    acc, acc_base = accuracy_score(y, p), accuracy_score(y, base)
    st.write(f"Data uji: {test.index.min().date()} sampai {test.index.max().date()}, "
             f"{len(test)} hari. Data ini tidak dipakai untuk melatih model.")
    a, b, c = st.columns(3)
    a.metric("Accuracy model", persen(acc))
    b.metric(f"Selalu menebak {majority}", persen(acc_base))
    c.metric("Macro F1 model", angka(f1_score(y, p, average="macro", labels=CLASSES)))
    if acc <= acc_base:
        st.warning(f"Model belum mengalahkan tebakan sederhana (selalu menjawab {majority}).")

    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    auc = [roc_auc_score((y == cls).astype(int), proba.loc[test.index, cls]) for cls in CLASSES]
    st.subheader("Per kelas")
    st.dataframe(pd.DataFrame({"Kelas": CLASSES, "Precision": [angka(v) for v in prec],
                               "Recall": [angka(v) for v in rec], "F1": [angka(v) for v in f1],
                               "AUC": [angka(v) for v in auc], "Jumlah hari": sup}), hide_index=True)
    st.subheader("Confusion matrix (baris = sebenarnya, kolom = perkiraan)")
    cm = confusion_matrix(y, p, labels=CLASSES)
    st.dataframe(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))
