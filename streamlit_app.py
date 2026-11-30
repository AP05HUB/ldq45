# Dashboard Analisis Saham LQ45 (Streamlit) - untuk Streamlit Community Cloud

import matplotlib
matplotlib.use("Agg")  # backend tanpa layar untuk server
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
import streamlit as st
from datetime import date
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["axes.grid"] = True


LQ45 = ["AADI", "ADMR", "ADRO", "AKRA", "AMMN", "AMRT", "ANTM", "ASII", "BBCA", "BBNI",
        "BBRI", "BBTN", "BMRI", "BRPT", "BUMI", "CPIN", "DEWA", "ELSA", "EMTK", "ERAA",
        "ESSA", "EXCL", "GGRM", "GOTO", "HRTA", "ICBP", "INCO", "INDF", "INDY", "INKP",
        "ISAT", "ITMG", "JPFA", "KLBF", "MBMA", "MDKA", "MEDC", "PGAS", "PTBA", "PWON",
        "SMGR", "TLKM", "UNTR", "UNVR", "WIFI"]

BENCHMARK = "^JKSE"          # IHSG
TD = 252                     # hari bursa per tahun
BURGUNDY, ROSE = "#7b1e3a", "#c98b9b"
pct_fmt = plt.FuncFormatter(lambda v, _: f"{v:.0%}")


def kode(t):
    """BBCA.JK -> BBCA"""
    return t.replace(".JK", "")


def parse_tickers(text):
    """Teks 'bbca, bbri tlkm' -> ['BBCA.JK','BBRI.JK','TLKM.JK']"""
    out = []
    for t in re.split(r"[,\s;]+", text or ""):
        t = t.strip().upper()
        if not t:
            continue
        if "." not in t and not t.startswith("^"):
            t += ".JK"
        if t not in out:
            out.append(t)
    return out


def download_close(tickers, start, end):
    """Unduh harga penutupan (adjusted) dari Yahoo Finance."""
    data = yf.download(tickers, start=start, end=end, auto_adjust=True,
                       progress=False, threads=True)
    if data is None or len(data) == 0:
        return pd.DataFrame()
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.dropna(how="all")


def get_prices(tickers, start, end, min_cov):
    """Ambil harga saham + IHSG. Saham dengan riwayat data terlalu pendek dikeluarkan."""
    close = download_close(tickers + [BENCHMARK], start, end)
    if close.empty or BENCHMARK not in close.columns or close[BENCHMARK].dropna().empty:
        raise ValueError("Data IHSG (^JKSE) gagal diambil dari Yahoo Finance. Periksa koneksi lalu coba lagi.")
    bench = close[BENCHMARK].dropna()
    stock = close.drop(columns=[BENCHMARK], errors="ignore").reindex(bench.index).ffill(limit=5)

    missing = [t for t in tickers if t not in stock.columns or stock[t].dropna().empty]
    cov = stock.notna().sum() / len(bench)
    short = [t for t in stock.columns if t not in missing and cov[t] < min_cov]
    ok = [t for t in stock.columns if t not in missing and t not in short]
    if len(ok) < 3:
        raise ValueError(
            f"Hanya {len(ok)} saham valid. Turunkan 'minimal riwayat data' atau periksa kode saham. "
            f"Tidak ditemukan: {', '.join(kode(t) for t in missing) or '-'}; "
            f"riwayat pendek: {', '.join(kode(t) for t in short) or '-'}.")
    prices = stock[ok].dropna()
    if len(prices) < 60:
        raise ValueError("Data bersama kurang dari 60 hari bursa. Perpanjang periode atau turunkan minimal riwayat data.")
    return prices, bench.reindex(prices.index), missing, short


def get_single_series(ticker, start, end):
    """Harga satu saham (untuk teknikal) bila tidak ada di himpunan analisis."""
    close = download_close([ticker], start, end)
    if close.empty or ticker not in close.columns:
        raise ValueError(f"Data harga {kode(ticker)} tidak ditemukan.")
    return close[ticker].dropna()


def text_fig(msg):
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.axis("off")
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12, wrap=True)
    plt.close(fig)
    return fig


def compute_stats(prices, bench, rf):
    ret = prices.pct_change().dropna()
    bret = bench.pct_change().dropna()
    ann_ret, ann_vol = ret.mean() * TD, ret.std() * np.sqrt(TD)
    bvar = bret.var()
    return dict(
        ret=ret, bret=bret,
        ann_ret=ann_ret, ann_vol=ann_vol,
        sharpe=(ann_ret - rf) / ann_vol,
        cum=prices.iloc[-1] / prices.iloc[0] - 1,
        beta=ret.apply(lambda s: s.cov(bret) / bvar),
        mdd=(prices / prices.cummax() - 1).min(),
        b_ann_ret=bret.mean() * TD, b_ann_vol=bret.std() * np.sqrt(TD),
        b_cum=bench.iloc[-1] / bench.iloc[0] - 1,
        b_mdd=(bench / bench.cummax() - 1).min(),
    )


def summary_table(prices, bench, st, rf):
    df = pd.DataFrame({
        "Saham": [kode(t) for t in prices.columns],
        "Harga Terakhir": prices.iloc[-1].values,
        "Return Kumulatif": st["cum"].values,
        "Return Tahunan": st["ann_ret"].values,
        "Volatilitas": st["ann_vol"].values,
        "Sharpe": st["sharpe"].values,
        "Beta vs IHSG": st["beta"].values,
        "Max Drawdown": st["mdd"].values,
    }).sort_values("Sharpe", ascending=False)
    ihsg = pd.DataFrame([{
        "Saham": "IHSG", "Harga Terakhir": bench.iloc[-1], "Return Kumulatif": st["b_cum"],
        "Return Tahunan": st["b_ann_ret"], "Volatilitas": st["b_ann_vol"],
        "Sharpe": (st["b_ann_ret"] - rf) / st["b_ann_vol"], "Beta vs IHSG": 1.0,
        "Max Drawdown": st["b_mdd"]}])
    df = pd.concat([ihsg, df], ignore_index=True)
    out = df.copy()
    out["Harga Terakhir"] = df["Harga Terakhir"].map("{:,.0f}".format)
    for c in ["Return Kumulatif", "Return Tahunan", "Volatilitas", "Max Drawdown"]:
        out[c] = df[c].map("{:.1%}".format)
    out["Sharpe"] = df["Sharpe"].map("{:.2f}".format)
    out["Beta vs IHSG"] = df["Beta vs IHSG"].map("{:.2f}".format)
    return out


def fig_perf(prices, bench, st, topn):
    top = st["cum"].sort_values(ascending=False).head(topn).index
    norm = prices[top] / prices[top].iloc[0] * 100
    fig, ax = plt.subplots(figsize=(11, 6))
    for c in norm.columns:
        ax.plot(norm.index, norm[c], lw=1.3, label=kode(c))
    ax.plot(bench.index, bench / bench.iloc[0] * 100, color="black", ls="--", lw=2.4, label="IHSG")
    ax.set_title(f"Kinerja Relatif {len(top)} Saham Return Kumulatif Tertinggi vs IHSG (Awal Periode = 100)", weight="bold")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Indeks harga (awal periode = 100)")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    fig.tight_layout()
    plt.close(fig)
    return fig


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def fig_tech(p, name):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(p, label="Harga", lw=1.3, color="#222")
    a1.plot(p.rolling(50).mean(), label="MA 50", lw=1.2, color="#e08a00")
    a1.plot(p.rolling(200).mean(), label="MA 200", lw=1.2, color=BURGUNDY)
    a1.set_title(f"{name}: Harga, Moving Average 50/200 Hari, dan RSI (14)", weight="bold")
    a1.set_ylabel("Harga (Rp)")
    a1.legend()
    r = rsi(p)
    a2.plot(r, color="#3b6ea5", lw=1.2)
    a2.axhline(70, color="red", ls="--", lw=0.8)
    a2.axhline(30, color="green", ls="--", lw=0.8)
    a2.set_ylim(0, 100)
    a2.set_ylabel("RSI (14)")
    a2.set_xlabel("Tanggal")
    fig.tight_layout()
    plt.close(fig)
    ma50, ma200 = p.rolling(50).mean().iloc[-1], p.rolling(200).mean().iloc[-1]
    sinyal_rsi = "jenuh beli (>70)" if r.iloc[-1] > 70 else "jenuh jual (<30)" if r.iloc[-1] < 30 else "netral"
    tren = ("harga di atas MA50 dan MA200" if p.iloc[-1] > max(ma50, ma200) else
            "harga di bawah MA50 dan MA200" if p.iloc[-1] < min(ma50, ma200) else
            "harga di antara MA50 dan MA200")
    info = (f"**{name}** | harga terakhir **{p.iloc[-1]:,.0f}** | RSI(14) **{r.iloc[-1]:.1f}** ({sinyal_rsi}) | {tren}")
    return fig, info


def fig_dd(prices, bench, st, topn):
    dd = prices / prices.cummax() - 1
    worst = st["mdd"].sort_values().head(topn).index
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for c in worst:
        ax.plot(dd.index, dd[c], lw=1.1, label=kode(c))
    ax.plot(bench.index, bench / bench.cummax() - 1, color="black", ls="--", lw=2.2, label="IHSG")
    ax.yaxis.set_major_formatter(pct_fmt)
    ax.set_title(f"Drawdown {len(worst)} Saham dengan Penurunan Terdalam vs IHSG", weight="bold")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Penurunan dari puncak sebelumnya")
    ax.legend(ncol=3, fontsize=8, loc="lower left")
    fig.tight_layout()
    plt.close(fig)
    return fig


def order_by_cluster(corr):
    """Urutkan saham menurut kemiripan (clustering) agar heatmap mudah dibaca."""
    dist = np.sqrt(np.clip(0.5 * (1 - corr.values), 0, None))
    np.fill_diagonal(dist, 0)
    idx = leaves_list(linkage(squareform(dist, checks=False), "average"))
    return corr.iloc[idx, idx]


def fig_corr(ret):
    corr = ret.corr()
    corr.index = corr.columns = [kode(c) for c in corr.columns]
    co = order_by_cluster(corr)
    n = len(co)
    size = max(7, min(14, n * 0.28))
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    sns.heatmap(co, annot=(n <= 20), fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True,
                cbar_kws={"label": "Korelasi"}, xticklabels=True, yticklabels=True, ax=ax,
                annot_kws={"size": 7})
    ax.tick_params(labelsize=7 if n > 20 else 9)
    ax.set_title("Korelasi Return Harian (Diurutkan per Kelompok Mirip)", weight="bold")
    fig.tight_layout()
    plt.close(fig)
    return corr, fig


def fig_riskreturn(prices, st):
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.scatter(st["ann_vol"], st["ann_ret"], s=60, color=BURGUNDY, alpha=0.85)
    for t in prices.columns:
        ax.annotate(kode(t), (st["ann_vol"][t], st["ann_ret"][t]), xytext=(4, 4),
                    textcoords="offset points", fontsize=7)
    ax.scatter(st["b_ann_vol"], st["b_ann_ret"], s=260, marker="*", color="black", label="IHSG", zorder=5)
    ax.xaxis.set_major_formatter(pct_fmt)
    ax.yaxis.set_major_formatter(pct_fmt)
    ax.set_xlabel("Risiko (volatilitas tahunan)")
    ax.set_ylabel("Return tahunan (rata-rata historis)")
    ax.set_title("Peta Risiko vs Return", weight="bold")
    ax.legend()
    fig.tight_layout()
    plt.close(fig)
    return fig


def optimize_portfolio(ret, rf, wmax, n_sim, seed=42):
    n = ret.shape[1]
    if wmax * n < 1 - 1e-9:
        raise ValueError(f"Bobot maksimum {wmax:.0%} terlalu kecil untuk {n} saham (minimal {1 / n:.1%}).")
    mu, cov = ret.mean().values * TD, ret.cov().values * TD
    bounds = [(0, wmax)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    w0 = np.full(n, 1 / n)
    opts = {"maxiter": 500, "ftol": 1e-10}
    vol = lambda w: np.sqrt(max(w @ cov @ w, 1e-12))

    r_mv = minimize(lambda w: w @ cov @ w, w0, method="SLSQP", bounds=bounds, constraints=cons, options=opts)
    r_sh = minimize(lambda w: -(w @ mu - rf) / vol(w), w0, method="SLSQP", bounds=bounds, constraints=cons, options=opts)
    r_hi = minimize(lambda w: -(w @ mu), w0, method="SLSQP", bounds=bounds, constraints=cons, options=opts)
    clean = lambda w: np.clip(w, 0, None) / np.clip(w, 0, None).sum()
    w_mv, w_sh, w_hi = clean(r_mv.x), clean(r_sh.x), clean(r_hi.x)

    # Garis efficient frontier
    front = []
    w_prev = w_mv
    for tr in np.linspace(w_mv @ mu, w_hi @ mu, 25):
        c = cons + [{"type": "eq", "fun": lambda w, tr=tr: w @ mu - tr}]
        r = minimize(lambda w: w @ cov @ w, w_prev, method="SLSQP", bounds=bounds, constraints=c, options=opts)
        if r.success:
            w_prev = clean(r.x)
            front.append((vol(w_prev), w_prev @ mu))
    front = np.array(front) if front else np.empty((0, 2))

    # Awan portofolio acak (hanya yang memenuhi batas bobot)
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.full(n, 0.3), int(n_sim))
    W = W[W.max(axis=1) <= wmax]
    p_ret = W @ mu
    p_vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W)) if len(W) else np.array([])

    stat = lambda w: dict(ret=w @ mu, vol=vol(w), sharpe=(w @ mu - rf) / vol(w))
    return dict(cols=list(ret.columns), mu=mu, cov=cov, w_sh=w_sh, w_mv=w_mv, w_eq=w0,
                s_sh=stat(w_sh), s_mv=stat(w_mv), s_eq=stat(w0),
                front=front, cloud_ret=p_ret, cloud_vol=p_vol,
                cloud_sh=(p_ret - rf) / p_vol if len(W) else np.array([]))


def fig_frontier(opt, ann_vol, ann_ret, n_sim):
    fig, ax = plt.subplots(figsize=(10.5, 7))
    ax.scatter(ann_vol, ann_ret, s=18, color="lightgray", edgecolor="gray", label="Saham individual", zorder=1)
    if len(opt["cloud_vol"]):
        sc = ax.scatter(opt["cloud_vol"], opt["cloud_ret"], c=opt["cloud_sh"], cmap="viridis", s=7, alpha=0.6, zorder=2)
        fig.colorbar(sc, label="Sharpe ratio (portofolio acak)")
    if len(opt["front"]):
        ax.plot(opt["front"][:, 0], opt["front"][:, 1], color=BURGUNDY, lw=2.4, label="Efficient frontier", zorder=3)
    s = opt["s_sh"]; ax.scatter(s["vol"], s["ret"], marker="*", s=420, color="red", edgecolor="k", label="Sharpe maksimum", zorder=5)
    s = opt["s_mv"]; ax.scatter(s["vol"], s["ret"], marker="D", s=130, color="orange", edgecolor="k", label="Varians minimum", zorder=5)
    s = opt["s_eq"]; ax.scatter(s["vol"], s["ret"], marker="s", s=100, color="white", edgecolor="k", label="Bobot sama", zorder=5)
    ax.xaxis.set_major_formatter(pct_fmt)
    ax.yaxis.set_major_formatter(pct_fmt)
    ax.set_xlabel("Risiko portofolio (volatilitas tahunan)")
    ax.set_ylabel("Return harapan tahunan")
    ax.set_title("Efficient Frontier Markowitz (Long-only dengan Batas Bobot)", weight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    plt.close(fig)
    return fig


def weights_table_and_fig(opt):
    wdf = pd.DataFrame({"Saham": [kode(c) for c in opt["cols"]],
                        "w_sh": opt["w_sh"], "w_mv": opt["w_mv"]})
    wdf = wdf[(wdf.w_sh >= 0.005) | (wdf.w_mv >= 0.005)].sort_values("w_sh", ascending=False)
    table = pd.DataFrame({"Saham": wdf["Saham"],
                          "Bobot Sharpe Maksimum": wdf["w_sh"].map("{:.1%}".format),
                          "Bobot Varians Minimum": wdf["w_mv"].map("{:.1%}".format)})
    top = wdf.head(15).iloc[::-1]
    y = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(top) + 1.5)))
    ax.barh(y + 0.2, top["w_sh"], height=0.4, color=BURGUNDY, label="Sharpe maksimum")
    ax.barh(y - 0.2, top["w_mv"], height=0.4, color=ROSE, label="Varians minimum")
    ax.set_yticks(y)
    ax.set_yticklabels(top["Saham"])
    ax.xaxis.set_major_formatter(pct_fmt)
    ax.set_xlabel("Bobot portofolio")
    ax.set_ylabel("Saham")
    ax.set_title("Bobot Portofolio Optimal (Maksimal 15 Saham Teratas)", weight="bold")
    ax.legend()
    fig.tight_layout()
    plt.close(fig)
    return table, fig


_FUND_CACHE = {}
_FIN_CACHE = {}


def fetch_fundamental(ticker):
    """Ambil info fundamental + riwayat dividen satu saham (di-cache)."""
    if ticker in _FUND_CACHE:
        return _FUND_CACHE[ticker]
    out = {"info": {}, "div": pd.Series(dtype=float)}
    try:
        t = yf.Ticker(ticker)
        try:
            out["info"] = t.info or {}
        except Exception:
            pass
        try:
            d = t.dividends
            if d is not None and len(d):
                d = d.copy()
                d.index = pd.DatetimeIndex(d.index).tz_localize(None)
                out["div"] = d
        except Exception:
            pass
    except Exception:
        pass
    _FUND_CACHE[ticker] = out
    return out


def fetch_all_fundamental(tickers):
    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(zip(tickers, ex.map(fetch_fundamental, tickers)))


def fetch_financials(ticker):
    """Laporan laba rugi dan neraca tahunan (di-cache)."""
    if ticker in _FIN_CACHE:
        return _FIN_CACHE[ticker]
    try:
        t = yf.Ticker(ticker)
        res = (t.financials, t.balance_sheet)
    except Exception:
        res = (None, None)
    _FIN_CACHE[ticker] = res
    return res


def _num(info, key, scale=1.0):
    try:
        v = float(info.get(key))
    except (TypeError, ValueError):
        return np.nan
    return v * scale if np.isfinite(v) else np.nan


def build_fund_table(prices, fund):
    rows = []
    last_day = prices.index[-1]
    for t in prices.columns:
        info, div = fund.get(t, {}).get("info", {}), fund.get(t, {}).get("div", pd.Series(dtype=float))
        price = prices[t].iloc[-1]
        dps12 = div[div.index > last_day - pd.Timedelta(days=365)].sum() if len(div) else 0.0
        yrs = div[div.index > last_day - pd.Timedelta(days=5 * 365)].index.year.nunique() if len(div) else 0
        rows.append({
            "Saham": kode(t), "Sektor": info.get("sector", "-") or "-",
            "Kapitalisasi (Rp T)": _num(info, "marketCap", 1e-12),
            "PER (x)": _num(info, "trailingPE"), "PBV (x)": _num(info, "priceToBook"),
            "EPS (Rp)": _num(info, "trailingEps"),
            "ROE (%)": _num(info, "returnOnEquity", 100), "ROA (%)": _num(info, "returnOnAssets", 100),
            "Net Margin (%)": _num(info, "profitMargins", 100), "DER (%)": _num(info, "debtToEquity"),
            "DPS 12 Bln (Rp)": dps12, "Yield Dividen (%)": dps12 / price * 100 if price else np.nan,
            "Payout (%)": _num(info, "payoutRatio", 100), "Thn Bayar Dividen (5 th)": yrs,
        })
    num = pd.DataFrame(rows).sort_values("Yield Dividen (%)", ascending=False).reset_index(drop=True)
    disp = num.copy()
    for c in num.columns:
        if c in ("Saham", "Sektor"):
            continue
        spec = "{:,.0f}" if c in ("EPS (Rp)", "DPS 12 Bln (Rp)", "Thn Bayar Dividen (5 th)") else "{:,.2f}"
        disp[c] = num[c].map(lambda v, s=spec: "-" if pd.isna(v) else s.format(v))
    return disp, num


def fig_div_yield(num):
    d = num.dropna(subset=["Yield Dividen (%)"])
    d = d[d["Yield Dividen (%)"] > 0].head(15).iloc[::-1]
    if d.empty:
        return text_fig("Tidak ada data dividen 12 bulan terakhir yang tersedia.")
    fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(d) + 1.5)))
    ax.barh(d["Saham"], d["Yield Dividen (%)"], color=BURGUNDY)
    ax.set_xlabel("Yield dividen 12 bulan terakhir (%)")
    ax.set_ylabel("Saham")
    ax.set_title("15 Saham dengan Yield Dividen Tertinggi", weight="bold")
    fig.tight_layout()
    plt.close(fig)
    return fig


def fig_value_quality(num):
    d = num.dropna(subset=["PBV (x)", "ROE (%)"])
    d = d[d["PBV (x)"] > 0]
    if d.empty:
        return text_fig("Data PBV/ROE tidak tersedia dari Yahoo Finance.")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    sc = ax.scatter(d["PBV (x)"], d["ROE (%)"], s=70, c=d["Yield Dividen (%)"].fillna(0), cmap="YlOrRd", edgecolor="k")
    for _, r in d.iterrows():
        ax.annotate(r["Saham"], (r["PBV (x)"], r["ROE (%)"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    fig.colorbar(sc, label="Yield dividen (%)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("PBV (x): valuasi terhadap nilai buku")
    ax.set_ylabel("ROE (%): profitabilitas")
    ax.set_title("Valuasi vs Profitabilitas (PBV vs ROE)", weight="bold")
    fig.tight_layout()
    plt.close(fig)
    return fig


def pick_row(df, names):
    if df is None or getattr(df, "empty", True):
        return None
    for n in names:
        if n in df.index:
            s = df.loc[n].dropna()
            if len(s):
                return s
    return None


def fig_financials(name, inc, bs):
    rev = pick_row(inc, ["Total Revenue", "Operating Revenue"])
    ni = pick_row(inc, ["Net Income", "Net Income Common Stockholders"])
    eq = pick_row(bs, ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"])
    if rev is None and ni is None:
        return text_fig(f"Laporan keuangan tahunan {name} tidak tersedia di Yahoo Finance.")
    df = pd.DataFrame({"Pendapatan": rev, "Laba Bersih": ni})
    df.index = pd.to_datetime(df.index).year
    df = df.groupby(level=0).first().sort_index() / 1e12
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["Pendapatan"].fillna(0), 0.4, color=ROSE, label="Pendapatan")
    ax.bar(x + 0.2, df["Laba Bersih"].fillna(0), 0.4, color=BURGUNDY, label="Laba bersih")
    ax.set_xticks(x)
    ax.set_xticklabels(df.index)
    ax.set_xlabel("Tahun buku")
    ax.set_ylabel("Rp triliun")
    ax.legend(loc="upper left")
    if eq is not None and ni is not None:
        e = pd.Series(eq.values, index=pd.to_datetime(eq.index).year)
        e = e.groupby(level=0).first()
        n_ = pd.Series(ni.values, index=pd.to_datetime(ni.index).year).groupby(level=0).first()
        roe = (n_ / e * 100).reindex(df.index)
        ax2 = ax.twinx()
        ax2.plot(x, roe.values, color="#e08a00", marker="o", lw=2, label="ROE (%)")
        ax2.set_ylabel("ROE (%)")
        ax2.grid(False)
        ax2.legend(loc="upper right")
    ax.set_title(f"{name}: Kinerja Keuangan Tahunan (Pendapatan, Laba Bersih, ROE)", weight="bold")
    fig.tight_layout()
    plt.close(fig)
    return fig


def fig_dps(name, div):
    if div is None or len(div) == 0:
        return text_fig(f"Tidak ada riwayat dividen {name} di Yahoo Finance.")
    a = div.groupby(div.index.year).sum().tail(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(a.index.astype(str), a.values, color=BURGUNDY)
    for i, v in enumerate(a.values):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Dividen per saham (Rp)")
    ax.set_title(f"{name}: Dividen per Saham per Tahun", weight="bold")
    fig.tight_layout()
    plt.close(fig)
    return fig


def fund_summary(num):
    ok = int((num[["PER (x)", "ROE (%)"]].notna().any(axis=1)).sum())
    if ok == 0:
        return "Data fundamental tidak berhasil diambil dari Yahoo Finance (kemungkinan pembatasan akses sementara). Coba lagi beberapa menit lagi."
    lines = []
    d = num[num["Yield Dividen (%)"] > 0].head(3)
    if len(d):
        lines.append("Yield dividen tertinggi: " + ", ".join(f"**{r.Saham}** ({r['Yield Dividen (%)']:.1f}%)" for _, r in d.iterrows()))
    r_ = num.dropna(subset=["ROE (%)"]).nlargest(3, "ROE (%)")
    if len(r_):
        lines.append("ROE tertinggi: " + ", ".join(f"**{r.Saham}** ({r['ROE (%)']:.1f}%)" for _, r in r_.iterrows()))
    p_ = num[num["PER (x)"] > 0].nsmallest(3, "PER (x)")
    if len(p_):
        lines.append("PER positif terendah: " + ", ".join(f"**{r.Saham}** ({r['PER (x)']:.1f}x)" for _, r in p_.iterrows()))
    return (f"Data fundamental tersedia untuk **{ok} dari {len(num)}** saham.  \n" + "  \n".join(lines) +
            "  \n*Catatan: DER bank tidak sebanding dengan sektor non-keuangan; rasio berasal dari Yahoo Finance dan perlu diverifikasi dengan laporan keuangan resmi emiten.*")


def build_interpretation(prices, st, corr, opt, wmax):
    n = prices.shape[1]
    n_out = int((st["cum"] > st["b_cum"]).sum())
    best, worst = st["sharpe"].idxmax(), st["sharpe"].idxmin()
    c = corr.values
    iu = np.triu_indices_from(c, k=1)
    k = c[iu].argmin()
    pair = f"{corr.index[iu[0][k]]}–{corr.columns[iu[1][k]]}"
    deep = st["mdd"].idxmin()
    order = np.argsort(opt["w_sh"])[::-1][:3]
    top3 = ", ".join(f"{kode(opt['cols'][i])} {opt['w_sh'][i]:.0%}" for i in order)
    s, e = opt["s_sh"], opt["s_eq"]
    return (
        f"1. **Kinerja dan imbal hasil terhadap risiko.** Dari {n} saham, **{n_out}** ({n_out / n:.0%}) mencatat return kumulatif "
        f"di atas IHSG ({st['b_cum']:.1%}) pada periode ini. Sharpe tertinggi: **{kode(best)}** ({st['sharpe'][best]:.2f}); "
        f"terendah: {kode(worst)} ({st['sharpe'][worst]:.2f}).\n\n"
        f"2. **Risiko dan diversifikasi.** Rata-rata korelasi antar saham **{c[iu].mean():.2f}**; pasangan dengan korelasi terendah "
        f"adalah {pair} ({c[iu][k]:.2f}). Penurunan terdalam dari puncak dialami **{kode(deep)}** ({st['mdd'][deep]:.1%}), "
        f"sebagai gambaran besarnya risiko kerugian sementara.\n\n"
        f"3. **Portofolio optimal.** Dengan batas bobot {wmax:.0%} per saham, portofolio Sharpe maksimum memberi return harapan "
        f"{s['ret']:.1%}, risiko {s['vol']:.1%}, Sharpe {s['sharpe']:.2f} (bobot sama: Sharpe {e['sharpe']:.2f}), dengan bobot terbesar: {top3}. "
        f"Bobot dihitung dari data historis sehingga sensitif terhadap periode dan asumsi suku bunga bebas risiko."
    )


DISCLAIMER = ("*Catatan: data historis tidak menjamin kinerja masa depan. Dashboard ini alat bantu analisis, bukan "
              "rekomendasi beli atau jual. Data bersumber dari Yahoo Finance dan dapat tertunda atau tidak lengkap.*")




# ======================= Cache agar analisis ulang cepat =======================
@st.cache_data(ttl=1800, show_spinner=False)
def cached_prices(tickers, start, end, min_cov):
    return get_prices(list(tickers), start, end, min_cov)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_single(ticker, start, end):
    return get_single_series(ticker, start, end)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_fund(tickers):
    return fetch_all_fundamental(list(tickers))


@st.cache_data(ttl=3600, show_spinner=False)
def cached_fin(ticker):
    return fetch_financials(ticker)


# ============================= Proses analisis =============================
def jalankan(p):
    tickers = parse_tickers(p["tickers"])
    if len(tickers) < 3:
        raise ValueError("Masukkan minimal 3 kode saham, dipisah koma. Contoh: BBCA, BBRI, TLKM")
    try:
        start_d = pd.to_datetime(p["start"])
        end_d = pd.to_datetime(p["end"]) if str(p["end"]).strip() else pd.Timestamp(date.today())
    except Exception:
        raise ValueError("Format tanggal tidak valid. Gunakan YYYY-MM-DD, misal 2021-01-01.")
    if start_d >= end_d:
        raise ValueError("Tanggal mulai harus lebih awal dari tanggal akhir.")
    rf, wmax = p["rf_pct"] / 100, p["wmax_pct"] / 100
    topn, n_sim = int(p["topn"]), int(p["n_sim"])
    start_q = start_d.date().isoformat()
    end_q = (end_d + pd.Timedelta(days=1)).date().isoformat()   # end pada yfinance bersifat eksklusif

    with st.spinner("Mengunduh harga saham dan IHSG..."):
        prices, bench, missing, short = cached_prices(tuple(tickers), start_q, end_q, p["cov_pct"] / 100)

    r = {"missing": missing, "short": short, "prices": prices, "cov_pct": p["cov_pct"], "wmax": wmax}
    st_ = compute_stats(prices, bench, rf)
    r["tbl"] = summary_table(prices, bench, st_, rf)
    r["f_perf"] = fig_perf(prices, bench, st_, topn)
    r["f_dd"] = fig_dd(prices, bench, st_, topn)
    corr, r["f_corr"] = fig_corr(st_["ret"])
    r["f_rr"] = fig_riskreturn(prices, st_)

    saham_t = parse_tickers(p["saham"])[0] if str(p["saham"]).strip() else prices.columns[0]
    p_series = prices[saham_t] if saham_t in prices.columns else cached_single(saham_t, start_q, end_q)
    r["f_tech"], r["tech_info"] = fig_tech(p_series, kode(saham_t))

    with st.spinner("Mengoptimasi portofolio..."):
        opt = optimize_portfolio(st_["ret"], rf, wmax, n_sim)
    r["f_ef"] = fig_frontier(opt, st_["ann_vol"], st_["ann_ret"], n_sim)
    r["bobot_tbl"], r["f_w"] = weights_table_and_fig(opt)
    r["interp"] = build_interpretation(prices, st_, corr, opt, wmax)
    s_sh, s_mv = opt["s_sh"], opt["s_mv"]
    r["port_info"] = (f"**Sharpe maksimum:** return {s_sh['ret']:.1%}, risiko {s_sh['vol']:.1%}, Sharpe {s_sh['sharpe']:.2f}  \n"
                      f"**Varians minimum:** return {s_mv['ret']:.1%}, risiko {s_mv['vol']:.1%}, Sharpe {s_mv['sharpe']:.2f}  \n"
                      f"*Optimasi long-only, bobot maksimum {wmax:.0%} per saham, {len(opt['cloud_vol']):,} portofolio acak ditampilkan.*")

    r["use_fund"] = p["use_fund"]
    if p["use_fund"]:
        with st.spinner("Mengambil data fundamental dan dividen (bisa 1 menit)..."):
            fund = cached_fund(tuple(prices.columns))
            r["fund_disp"], fund_num = build_fund_table(prices, fund)
            r["fund_info"] = fund_summary(fund_num)
            r["f_yield"], r["f_val"] = fig_div_yield(fund_num), fig_value_quality(fund_num)
            if saham_t not in fund:
                fund[saham_t] = fetch_fundamental(saham_t)
            inc, bs = cached_fin(saham_t)
            r["f_fin"] = fig_financials(kode(saham_t), inc, bs)
            r["f_dps"] = fig_dps(kode(saham_t), fund[saham_t]["div"])

    now = pd.Timestamp.now(tz="Asia/Jakarta").strftime("%d %b %Y %H:%M WIB")
    status = (f"Diperbarui: **{now}** | Data harga: **{prices.index.min().date()}** s.d. **{prices.index.max().date()}** "
              f"({len(prices)} hari bursa) | **{prices.shape[1]}** saham dianalisis")
    if missing:
        status += f"  \nTidak ditemukan di Yahoo Finance: **{', '.join(kode(t) for t in missing)}**"
    if short:
        status += (f"  \nDikeluarkan karena riwayat data pendek (< {p['cov_pct']}% periode): **{', '.join(kode(t) for t in short)}**. "
                   f"Turunkan 'minimal riwayat data' untuk menyertakannya.")
    r["status"] = status
    return r


# ================================ Tampilan ================================
st.set_page_config(page_title="Dashboard Analisis Saham LQ45", page_icon="📈", layout="wide")
st.title("Dashboard Analisis Saham LQ45")
st.caption("Harga, fundamental, dan dividen dari Yahoo Finance, diperbarui setiap analisis dijalankan. "
           "Hasil berbasis data historis dan bukan rekomendasi investasi.")

with st.expander("Parameter analisis", expanded=True):
    with st.form("params"):
        tickers_text = st.text_area("Kode saham (dipisah koma; akhiran .JK otomatis)", value=", ".join(LQ45), height=120)
        c1, c2 = st.columns(2)
        start_in = c1.text_input("Tanggal mulai (YYYY-MM-DD)", value="2021-01-01")
        end_in = c2.text_input("Tanggal akhir (kosong = hari ini)", value="")
        c3, c4 = st.columns(2)
        rf_in = c3.number_input("Suku bunga bebas risiko (% per tahun)", value=6.5, step=0.1)
        wmax_in = c4.slider("Bobot maksimum per saham (%)", 5, 100, 15)
        cov_in = st.slider("Minimal riwayat data (% dari periode)", 30, 100, 70, step=5)
        topn_in = st.slider("Jumlah saham pada grafik kinerja & drawdown", 5, 20, 10)
        saham_in = st.text_input("Saham untuk analisis teknikal & laporan keuangan", value="BBCA")
        sim_in = st.slider("Jumlah simulasi portofolio acak", 2000, 30000, 10000, step=1000)
        fund_in = st.checkbox("Sertakan fundamental & dividen (lebih lambat)", value=True)
        submitted = st.form_submit_button("Analisis", type="primary")

if submitted:
    st.session_state["params"] = dict(tickers=tickers_text, start=start_in, end=end_in, rf_pct=rf_in,
                                      wmax_pct=wmax_in, cov_pct=cov_in, topn=topn_in, saham=saham_in,
                                      n_sim=sim_in, use_fund=fund_in)
params = st.session_state.get("params")
if not params:
    st.info("Atur parameter di atas lalu tekan **Analisis**. Proses pertama bisa memakan waktu sekitar 1 menit.")
    st.stop()

try:
    R = jalankan(params)
except ValueError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"Gagal mengambil atau menganalisis data: {e}")
    st.stop()

st.markdown(R["status"])
t1, t2, t3, t4, t5, t6 = st.tabs(["Ringkasan", "Teknikal", "Risiko", "Korelasi", "Portofolio Optimal", "Fundamental & Dividen"])

with t1:
    st.markdown(R["interp"])
    st.markdown(DISCLAIMER)
    st.subheader("Statistik return & risiko (urut Sharpe)")
    st.dataframe(R["tbl"], hide_index=True)
    st.pyplot(R["f_perf"])
with t2:
    st.markdown(R["tech_info"])
    st.pyplot(R["f_tech"])
with t3:
    st.pyplot(R["f_dd"])
    st.pyplot(R["f_rr"])
with t4:
    st.pyplot(R["f_corr"])
with t5:
    st.pyplot(R["f_ef"])
    st.markdown(R["port_info"])
    st.pyplot(R["f_w"])
    st.subheader("Bobot portofolio optimal")
    st.dataframe(R["bobot_tbl"], hide_index=True)
with t6:
    if R["use_fund"]:
        st.markdown(R["fund_info"])
        st.subheader("Rasio fundamental & dividen (urut yield dividen)")
        st.dataframe(R["fund_disp"], hide_index=True)
        st.pyplot(R["f_yield"])
        st.pyplot(R["f_val"])
        st.pyplot(R["f_fin"])
        st.pyplot(R["f_dps"])
    else:
        st.info("Analisis fundamental dinonaktifkan. Centang opsinya pada parameter lalu tekan Analisis.")
