"""
Al/Sat İndikatörü — hesaplama modülü
====================================
Stratejiler:
  1) trend : EMA kısa/uzun kesişimi + ADX filtresi
  2) dip   : RSI aşırı alım/satım + Bollinger bandı teyidi
  3) karma : Trend + momentum (MACD, RSI) + hacim puanlaması

Tüm eşikler AYARLAR sözlüğünden gelir; arayüzdeki "Ayarlar" sekmesinden değiştirilir.
Bu bir eğitim aracıdır, yatırım tavsiyesi değildir.
"""
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

KLASOR = os.path.dirname(os.path.abspath(__file__))
AYAR_DOSYASI = os.path.join(KLASOR, "ayarlar.json")
BIST_DOSYASI = os.path.join(KLASOR, "bist100.txt")

VARSAYILAN = {
    # strateji
    "ema_kisa": 20, "ema_uzun": 50, "adx_esik": 20,
    "rsi_periyot": 14, "rsi_alt": 32, "rsi_ust": 68,
    "bb_periyot": 20, "bb_std": 2.0,
    "karma_esik": 3, "hacim_kat": 1.2,
    "stop_atr": 2.0, "komisyon": 0.002,
    # takip / bildirim
    "takip_listesi": "THYAO.IS, ASELS.IS, GARAN.IS, BIMAS.IS, EREGL.IS, KCHOL.IS, TUPRS.IS, SISE.IS",
    "takip_dk": "5",
    "telegram_token": "", "telegram_chat_id": "", "telegram_acik": False,
}

# Liste değişebilir: bist100.txt dosyasını düzenleyerek güncelleyebilirsin.
BIST100_VARSAYILAN = """AEFES AGHOL AKBNK AKSA AKSEN ALARK ALFAS ALTNY ANSGR ARCLK ASELS ASTOR
BALSU BIMAS BRSAN BRYAT BSOKE BTCIM CANTE CCOLA CIMSA CLEBI CWENE DOAS DOHOL DSTKF
ECILC EFOR EGEEN EKGYO ENERY ENJSA ENKAI EREGL EUPWR FENER FROTO GARAN GENIL GESAN
GLRMK GRSEL GRTHO GSRAY GUBRF HALKB HEKTS ISCTR ISMEN IZENR KCAER KCHOL KONTR KRDMD
KTLEV KUYAS LMKDC MAGEN MAVI MGROS MIATK MPARK OBAMS ODAS OTKAR OYAKC PASEU PATEK
PETKM PGSUS QUAGR RALYH REEDR SAHOL SASA SISE SKBNK SOKM TABGD TAVHL TCELL THYAO
TKFEN TOASO TRALT TRENJ TRMET TSKB TSPOR TTKOM TTRAK TUKAS TUPRS TUREG TURSG ULKER
VAKBN VESTL YEOTK YKBNK ZOREN"""


def ayar_yukle():
    a = dict(VARSAYILAN)
    try:
        with open(AYAR_DOSYASI, encoding="utf-8") as f:
            a.update(json.load(f))
    except Exception:
        pass
    return a


def ayar_kaydet(a):
    with open(AYAR_DOSYASI, "w", encoding="utf-8") as f:
        json.dump(a, f, ensure_ascii=False, indent=2)


AYARLAR = ayar_yukle()


def bist_listesi():
    if not os.path.exists(BIST_DOSYASI):
        with open(BIST_DOSYASI, "w", encoding="utf-8") as f:
            f.write(BIST100_VARSAYILAN)
    with open(BIST_DOSYASI, encoding="utf-8") as f:
        kodlar = f.read().replace(",", " ").split()
    return [k.upper() if k.upper().endswith(".IS") else k.upper() + ".IS" for k in kodlar]


# ---------------------------------------------------------------- veri
def _temizle(df):
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if len(df) < 60:
        raise ValueError("En az 60 bar veri gerekli.")
    return df


def veri_yukle(ticker=None, csv=None, period="2y", interval="1d"):
    if csv:
        return _temizle(pd.read_csv(csv, parse_dates=[0], index_col=0))
    import yfinance as yf
    df = yf.download(ticker, period=period, interval=interval,
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return _temizle(df)


def toplu_veri_yukle(kodlar, period="1y", interval="1d"):
    """Çok hisseyi tek istekte indirir. {kod: df} döner, veri gelmeyenler atlanır."""
    import yfinance as yf
    ham = yf.download(kodlar, period=period, interval=interval, auto_adjust=True,
                      progress=False, group_by="ticker", threads=True)
    sonuc = {}
    for k in kodlar:
        try:
            sonuc[k] = _temizle(ham[k] if len(kodlar) > 1 else ham)
        except Exception:
            pass
    return sonuc


# ---------------------------------------------------------------- göstergeler
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - pc).abs(),
                    (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(plus_dm, df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * pd.Series(minus_dm, df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0)


def gostergeleri_ekle(df, a=None):
    a = a or AYARLAR
    df = df.copy()
    c = df["Close"]
    df["EMA_kisa"] = ema(c, int(a["ema_kisa"]))
    df["EMA_uzun"] = ema(c, int(a["ema_uzun"]))
    df["EMA200"] = ema(c, 200)
    df["RSI"] = rsi(c, int(a["rsi_periyot"]))
    df["ADX"] = adx(df)
    df["ATR"] = atr(df)
    n = int(a["bb_periyot"])
    mid, sd = c.rolling(n).mean(), c.rolling(n).std()
    df["BB_ust"], df["BB_orta"], df["BB_alt"] = mid + a["bb_std"] * sd, mid, mid - a["bb_std"] * sd
    df["MACD"] = ema(c, 12) - ema(c, 26)
    df["MACD_sinyal"] = ema(df["MACD"], 9)
    df["Hacim_ort"] = df["Volume"].rolling(20).mean()
    return df


# ---------------------------------------------------------------- stratejiler
# Sinyal: +1 = AL, -1 = SAT, 0 = bekle
def strateji_trend(df, a=None):
    a = a or AYARLAR
    k, u = df["EMA_kisa"], df["EMA_uzun"]
    yukari = (k > u) & (k.shift() <= u.shift())
    asagi = (k < u) & (k.shift() >= u.shift())
    return np.select([yukari & (df["ADX"] > a["adx_esik"]), asagi], [1, -1], 0)


def strateji_dip(df, a=None):
    a = a or AYARLAR
    alt, ust = a["rsi_alt"], a["rsi_ust"]
    alt_temas = (df["Low"] <= df["BB_alt"]).rolling(5).max().fillna(0).astype(bool)
    ust_temas = (df["High"] >= df["BB_ust"]).rolling(5).max().fillna(0).astype(bool)
    al = (df["RSI"].shift() < alt) & (df["RSI"] >= alt) & alt_temas
    sat = (df["RSI"].shift() > ust) & (df["RSI"] <= ust) & ust_temas
    return np.select([al, sat], [1, -1], 0)


def karma_puan(df, a=None):
    a = a or AYARLAR
    p = pd.Series(0.0, index=df.index)
    p += np.where(df["Close"] > df["EMA200"], 1, -1)
    p += np.where(df["EMA_kisa"] > df["EMA_uzun"], 1, -1)
    p += np.where(df["MACD"] > df["MACD_sinyal"], 1, -1)
    p += np.where(df["RSI"] > 50, 1, -1)
    hacim_yuksek = df["Volume"] > a["hacim_kat"] * df["Hacim_ort"]
    p += np.where(hacim_yuksek, np.sign(df["Close"].diff()).fillna(0), 0)
    return p


def strateji_karma(df, a=None):
    a = a or AYARLAR
    p = karma_puan(df, a)
    df["Karma_puan"] = p
    e = a["karma_esik"]
    al = (p >= e) & (p.shift() < e)
    sat = (p <= -e) & (p.shift() > -e)
    return np.select([al, sat], [1, -1], 0)


STRATEJILER = {"trend": strateji_trend, "dip": strateji_dip, "karma": strateji_karma}


# ---------------------------------------------------------------- backtest
def backtest(df, sinyal, a=None):
    """Long-only: AL'da gir, SAT sinyali ya da ATR stop'unda çık.
    Sinyal kapanışta oluşur, işlem bir sonraki açılışta yapılır."""
    a = a or AYARLAR
    komisyon, stop_atr = a["komisyon"], a["stop_atr"]
    o, l, at = df["Open"].values, df["Low"].values, df["ATR"].values
    sinyal = np.asarray(sinyal)
    islemler, poz, giris, stop, gt = [], False, 0.0, 0.0, None
    sermaye = [1.0]
    for i in range(1, len(df)):
        s = sinyal[i - 1]
        if not poz and s == 1:
            poz, giris, stop, gt = True, o[i], o[i] - stop_atr * at[i - 1], df.index[i]
        elif poz and (s == -1 or l[i] <= stop):
            cikis = o[i] if s == -1 else min(o[i], stop)
            g = cikis / giris - 1 - komisyon
            islemler.append((gt, df.index[i], giris, cikis, g))
            sermaye.append(sermaye[-1] * (1 + g))
            poz = False
    if poz:
        g = df["Close"].iloc[-1] / giris - 1 - komisyon
        islemler.append((gt, df.index[-1], giris, df["Close"].iloc[-1], g))
        sermaye.append(sermaye[-1] * (1 + g))

    t = pd.DataFrame(islemler, columns=["Giris", "Cikis", "GirisFiyat", "CikisFiyat", "Getiri"])
    eq = np.array(sermaye)
    dd = (eq / np.maximum.accumulate(eq) - 1).min() if len(eq) > 1 else 0
    return t, {
        "Islem": len(t),
        "Kazanma%": round(float(100 * (t["Getiri"] > 0).mean()), 1) if len(t) else 0.0,
        "Toplam%": round(float(100 * (eq[-1] - 1)), 1),
        "AlTut%": round(float(100 * (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1)), 1),
        "MaxDD%": round(float(100 * dd), 1),
    }


# ---------------------------------------------------------------- tarama
def hisse_ozeti(kod, df, son_bar=1, a=None):
    """Tarama tablosu için tek satır: son değerler + son `son_bar` bardaki sinyaller."""
    a = a or AYARLAR
    df = gostergeleri_ekle(df, a)
    sinyal = {isim: np.asarray(fn(df, a)) for isim, fn in STRATEJILER.items()}
    son = df.iloc[-1]
    satir = {
        "Hisse": kod.replace(".IS", ""),
        "Fiyat": round(float(son["Close"]), 2),
        "Degisim%": round(float(100 * (son["Close"] / df["Close"].iloc[-2] - 1)), 2),
        "RSI": round(float(son["RSI"]), 0),
        "Puan": int(son["Karma_puan"]),
    }
    al = sat = 0
    for isim, s in sinyal.items():
        pencere = s[-son_bar:]
        v = "AL" if (pencere == 1).any() else "SAT" if (pencere == -1).any() else ""
        satir[isim] = v
        al += v == "AL"
        sat += v == "SAT"
    satir["Ozet"] = "AL" if al > sat else "SAT" if sat > al else ""
    return satir


def bist_tara(kodlar, period="1y", interval="1d", son_bar=1, a=None):
    veri = toplu_veri_yukle(kodlar, period, interval)
    satirlar = []
    for kod, df in veri.items():
        try:
            satirlar.append(hisse_ozeti(kod, df, son_bar, a))
        except Exception:
            pass
    eksik = [k for k in kodlar if k not in veri]
    return satirlar, eksik


# ---------------------------------------------------------------- telegram
def telegram_gonder(mesaj, token, chat_id, zaman_asimi=10):
    url = f"https://api.telegram.org/bot{token.strip()}/sendMessage"
    veri = urllib.parse.urlencode({"chat_id": str(chat_id).strip(), "text": mesaj}).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=veri), timeout=zaman_asimi) as r:
        cevap = json.loads(r.read().decode())
    if not cevap.get("ok"):
        raise RuntimeError(cevap.get("description", "Telegram hatası"))
    return True


def telegram_chat_id_bul(token, zaman_asimi=10):
    """Bota bir mesaj attıktan sonra çağrılır; son yazan kişinin chat id'sini döndürür."""
    url = f"https://api.telegram.org/bot{token.strip()}/getUpdates"
    with urllib.request.urlopen(url, timeout=zaman_asimi) as r:
        cevap = json.loads(r.read().decode())
    for u in reversed(cevap.get("result", [])):
        m = u.get("message") or u.get("channel_post")
        if m:
            return str(m["chat"]["id"])
    return None
