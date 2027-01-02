"""
Al/Sat İndikatörü — Telefon / web sürümü (Streamlit)
====================================================
Streamlit Community Cloud'da çalışır; telefondan tarayıcıyla açılır.
Hesaplamalar masaüstü programıyla aynı modülden gelir: al_sat_indikatoru.py
Bu bir eğitim aracıdır, yatırım tavsiyesi değildir.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd
import json
import os
import sys

import streamlit as st

# Hesap modülü bir üst klasörde (deponun kökünde)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import al_sat_indikatoru as ind  # noqa: E402

st.set_page_config(page_title="Al/Sat İndikatörü", page_icon="📈", layout="centered")

HIZLI = ["THYAO", "ASELS", "GARAN", "BIMAS", "EREGL", "KCHOL", "TUPRS", "SISE"]
TARAMA_DONEMI = {"1d": "1y", "1h": "60d", "1wk": "5y"}


# ------------------------------------------------------------- veri (15 dk önbellek)
@st.cache_data(ttl=900, show_spinner=False)
def tek_veri(kod, period, interval):
    return ind.veri_yukle(kod, None, period, interval)


@st.cache_data(ttl=900, show_spinner=False)
def toplu_veri(kodlar, period, interval):
    return ind.toplu_veri_yukle(list(kodlar), period, interval)


def kod_duzelt(kod):
    kod = kod.strip().upper()
    return kod if not kod or "." in kod else kod + ".IS"


# ------------------------------------------------------------- ayarlar (yan menü)
with st.sidebar:
    st.header("⚙ Ayarlar")
    st.caption("Değiştirince sonuçlar anında güncellenir. Sayfa yenilenince varsayılana döner.")
    A = dict(ind.AYARLAR)
    A["ema_kisa"] = st.number_input("Kısa EMA", 2, 100, int(A["ema_kisa"]))
    A["ema_uzun"] = st.number_input("Uzun EMA", 5, 300, int(A["ema_uzun"]))
    A["adx_esik"] = st.number_input("ADX eşiği", 0, 60, int(A["adx_esik"]))
    A["rsi_alt"] = st.number_input("RSI alt (AL)", 5, 50, int(A["rsi_alt"]))
    A["rsi_ust"] = st.number_input("RSI üst (SAT)", 50, 95, int(A["rsi_ust"]))
    A["karma_esik"] = st.slider("Karma puan eşiği", 1, 5, int(A["karma_esik"]))
    A["stop_atr"] = st.number_input("Stop (ATR katı)", 0.5, 10.0, float(A["stop_atr"]), 0.5)
    if A["ema_kisa"] >= A["ema_uzun"]:
        st.error("Kısa EMA, uzun EMA'dan küçük olmalı.")
        st.stop()


# ------------------------------------------------------------- grafik
def grafik(df, sinyaller, baslik):
    fig, ax = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1, 1]})
    ax[0].plot(df.index, df["Close"], color="#333", lw=1.2, label="Kapanış")
    ax[0].plot(df.index, df["EMA_kisa"], lw=0.9, label=f"EMA{A['ema_kisa']}")
    ax[0].plot(df.index, df["EMA_uzun"], lw=0.9, label=f"EMA{A['ema_uzun']}")
    ax[0].fill_between(df.index, df["BB_alt"], df["BB_ust"], color="grey", alpha=0.1)
    isaret = {"trend": "o", "dip": "s", "karma": "^"}
    for ad, s in sinyaller.items():
        s = pd.Series(s, index=df.index)
        al, sat = df.index[s == 1], df.index[s == -1]
        ax[0].scatter(al, df.loc[al, "Low"] * 0.98, marker=isaret[ad], color="green",
                      s=40, edgecolor="k", lw=0.4, label=f"AL ({ad})", zorder=5)
        ax[0].scatter(sat, df.loc[sat, "High"] * 1.02, marker=isaret[ad], color="red",
                      s=40, edgecolor="k", lw=0.4, label=f"SAT ({ad})", zorder=5)
    ax[0].set_title(baslik, fontsize=11)
    ax[0].legend(loc="upper left", fontsize=6, ncol=3)
    ax[1].plot(df.index, df["RSI"], color="purple", lw=1)
    ax[1].axhline(A["rsi_ust"], ls="--", color="red", lw=0.7)
    ax[1].axhline(A["rsi_alt"], ls="--", color="green", lw=0.7)
    ax[1].set_ylabel("RSI", fontsize=8)
    p = df["Karma_puan"]
    ax[2].bar(df.index, p, color=np.where(p >= 0, "green", "red"), width=1)
    ax[2].axhline(A["karma_esik"], ls="--", color="k", lw=0.6)
    ax[2].axhline(-A["karma_esik"], ls="--", color="k", lw=0.6)
    ax[2].set_ylabel("Karma", fontsize=8)
    for a in ax:
        a.tick_params(labelsize=7)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def renkle(v):
    return {"AL": "color:#1a9850;font-weight:bold", "SAT": "color:#d73027;font-weight:bold"}.get(v, "")


# ------------------------------------------------------------- Bugün: bulut taramasının kayıtları
KAYIT_DOSYASI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gorulen.json")


def kayit_oku():
    try:
        with open(KAYIT_DOSYASI, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


@st.cache_data(ttl=900, show_spinner=False)
def endeks_veri():
    import yfinance as yf
    df = yf.download("XU100.IS", period="6mo", interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"].dropna()


def gun_adi(t):
    gunler = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
    g = pd.Timestamp(t)
    return f"{g.day:02d}.{g.month:02d}.{g.year} {gunler[g.weekday()]}"


def yonlu_degisim(yon, eski, yeni):
    if not eski or not yeni:
        return None
    d = 100 * (yeni / eski - 1)
    return round(d if yon == "AL" else -d, 2)


def teyit_yazisi(k):
    if k.get("durum") == "iptal" or k.get("teyit") is False:
        return "❌ kayboldu"
    if k.get("teyit") or k.get("durum") == "tamam":
        return "✅ teyitli"
    return "⏳ bekliyor"


def renkle_sayi(v):
    if isinstance(v, (int, float)) and not pd.isna(v):
        return "color:#1a9850" if v > 0 else "color:#d73027" if v < 0 else ""
    return ""


# ------------------------------------------------------------- sayfa
st.title("📈 Al/Sat İndikatörü")
sekme_bugun, sekme_sim, sekme_analiz, sekme_tara = st.tabs(["📡 Bugün", "🎲 Simülasyon", "Analiz", "BIST Tarama"])

# --- Bugün
with sekme_bugun:
    d = kayit_oku()
    kayit, kapanis = d.get("kayit", []), d.get("kapanis", [])
    gunler = sorted({k["tarih"] for k in kayit} | {k["tarih"] for k in kapanis}, reverse=True)
    st.caption("Telegram'a gelen her şey burada. Kayıtlar bulut taramasıyla birkaç dakika gecikmeli güncellenir; "
               "fiyatlar ~15 dk gecikmeli. Gerçek fiyatı işlemden önce eTrader'da kontrol et.")

    try:
        c = endeks_veri()
        ema50 = c.ewm(span=50, adjust=False).mean()
        son, onceki = float(c.iloc[-1]), float(c.iloc[-2])
        guclu = son > float(ema50.iloc[-1])
        p1, p2 = st.columns(2)
        p1.metric("BIST 100", f"{son:,.0f}".replace(",", "."), f"{100 * (son / onceki - 1):+.2f}%")
        p2.metric("Piyasa", "Güçlü 🟢" if guclu else "Zayıf ⚠️",
                  "50 günlük ortalamanın üstünde" if guclu else "50 günlük ortalamanın altında",
                  delta_color="normal" if guclu else "inverse")
    except Exception:
        st.caption("BIST 100 verisi şu an alınamadı.")

    if not gunler:
        st.info("Henüz kayıt yok. Bulut tarama seans saatlerinde sinyal buldukça burada görünecek.")
    else:
        gun = st.selectbox("Gün", gunler[:15], format_func=gun_adi)
        gun_sinyal = sorted([k for k in kayit if k["tarih"] == gun], key=lambda k: k.get("saat", ""))
        gun_kapanis = [k for k in kapanis if k["tarih"] == gun]

        kodlar = tuple(sorted({k["kod"] + ".IS" for k in gun_sinyal + gun_kapanis}))
        guncel = {}
        if kodlar:
            try:
                with st.spinner("Güncel fiyatlar alınıyor…"):
                    veri = toplu_veri(kodlar, "6mo", "1d")
                guncel = {k.replace(".IS", ""): float(v["Close"].iloc[-1]) for k, v in veri.items()}
            except Exception:
                st.caption("Güncel fiyatlar alınamadı.")

        st.subheader("⏰ Kapanış öncesi adaylar")
        if not gun_kapanis:
            st.caption("Bu gün için kapanış adayı yok (adaylar hafta içi ~17:47'de gelir).")
        else:
            satirlar = []
            for k in sorted(gun_kapanis, key=lambda k: (k["yon"] != "AL", -k.get("skor", 0))):
                g = guncel.get(k["kod"])
                satirlar.append({"Hisse": k["kod"], "Yön": k["yon"], "Puan": k.get("puan"),
                                 "17:47 fiyat": k.get("fiyat_1747"), "Kapanış": k.get("kapanis"),
                                 "Güncel": round(g, 2) if g else None,
                                 "Şu ana kadar %": yonlu_degisim(k["yon"], k.get("kapanis") or k.get("fiyat_1747"), g),
                                 "Ertesi gün %": k.get("g1"), "5 gün %": k.get("g5")})
            t = pd.DataFrame(satirlar)
            yuzde = ["Şu ana kadar %", "Ertesi gün %", "5 gün %"]
            st.dataframe(t.style.map(renkle, subset=["Yön"]).map(renkle_sayi, subset=yuzde)
                         .format({c: "{:+.2f}" for c in yuzde} | {"17:47 fiyat": "{:.2f}", "Kapanış": "{:.2f}",
                                                                 "Güncel": "{:.2f}"}, na_rep="–"),
                         hide_index=True, use_container_width=True)
            st.caption("% sütunları sinyal yönündedir: AL'da yükseliş, SAT'ta düşüş artı yazılır.")

        st.subheader("📊 Günün sinyalleri")
        if not gun_sinyal:
            st.caption("Bu gün için sinyal yok.")
        else:
            teyitli = sum(teyit_yazisi(k) == "✅ teyitli" for k in gun_sinyal)
            kaybolan = sum(teyit_yazisi(k) == "❌ kayboldu" for k in gun_sinyal)
            st.caption(f"{len(gun_sinyal)} sinyal · {teyitli} kapanışta teyitli · {kaybolan} kayboldu · "
                       f"{len(gun_sinyal) - teyitli - kaybolan} bekliyor")
            satirlar = []
            for k in gun_sinyal:
                g = guncel.get(k["kod"])
                satirlar.append({"Saat": k.get("saat", ""), "Hisse": k["kod"], "Yön": k["yon"],
                                 "Strateji": k["strateji"], "Sinyal fiyatı": k.get("fiyat"),
                                 "Güncel": round(g, 2) if g else None,
                                 "Şu ana kadar %": yonlu_degisim(k["yon"], k.get("fiyat"), g),
                                 "Kapanış teyidi": teyit_yazisi(k),
                                 "Piyasa": "⚠️ zayıf" if k.get("piyasa") == "zayif" else
                                           ("güçlü" if k.get("piyasa") == "guclu" else "–"),
                                 "5 gün %": k.get("yonlu")})
            t = pd.DataFrame(satirlar)
            yuzde = ["Şu ana kadar %", "5 gün %"]
            st.dataframe(t.style.map(renkle, subset=["Yön"]).map(renkle_sayi, subset=yuzde)
                         .format({c: "{:+.2f}" for c in yuzde} | {"Sinyal fiyatı": "{:.2f}", "Güncel": "{:.2f}"},
                                 na_rep="–"),
                         hide_index=True, use_container_width=True)

        secenek = sorted({k["kod"] for k in gun_sinyal + gun_kapanis})
        if secenek:
            st.subheader("🔍 Hızlı grafik")
            sec = st.selectbox("Hisse", secenek)
            try:
                gdf = ind.gostergeleri_ekle(tek_veri(sec + ".IS", "6mo", "1d"), A)
                gsin = {isim: np.asarray(fn(gdf, A)) for isim, fn in ind.STRATEJILER.items()}
                st.pyplot(grafik(gdf, gsin, f"{sec} — son 6 ay"), use_container_width=True)
            except Exception as e:
                st.caption(f"Grafik alınamadı: {e}")

    with st.expander("📈 Güncel karne"):
        try:
            import bulut_tarama as bt
            st.text(bt.degerlendirme_yap(bt.durum_yukle(), "📈 Güncel karne"))
        except Exception as e:
            st.caption(f"Karne hesaplanamadı: {e}")

    if st.button("🔄 Fiyatları yenile", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# --- Simülasyon
with sekme_sim:
    st.caption("Sistemin GERÇEK sinyal sonuçlarından rastgele seçerek binlerce farklı işlem sırası dener. "
               "\"Bu sinyallerle işlem yapsaydım ne olurdu, kötü bir dönemde ne kadar kaybederdim?\" sorusunu "
               "para yatırmadan cevaplar. Geleceği bilmez; sadece geçmiş sonuçlara göre ihtimalleri gösterir.")
    try:
        import bulut_tarama as bt
        dsim = kayit_oku()
        kp_sim = dsim.get("kapanis", [])
        tamam_sim = [k for k in dsim.get("kayit", []) if k.get("durum") == "tamam"]
        kp_al = [k for k in kp_sim if k["yon"] == "AL" and "g5" in k]
        kaynaklar = {"⏰ Kapanış AL (kapanışta al, 5 gün tut)": [k["g5"] for k in kp_al]}
        kiyas = {"⏰ Kapanış AL (kapanışta al, 5 gün tut)": [k["g5_endeks"] for k in kp_al if "g5_endeks" in k]}
        for isim in ind.STRATEJILER:
            grp = [k for k in tamam_sim if k["strateji"] == isim and k["yon"] == "AL"]
            kaynaklar[f"{isim} AL (5 gün)"] = [k["yonlu"] for k in grp]
            kiyas[f"{isim} AL (5 gün)"] = [k["endeks"] for k in grp if "endeks" in k]
        kaynaklar["⏰ Kapanış SAT (açığa satış, 5 gün)"] = [k["g5"] for k in kp_sim if k["yon"] == "SAT" and "g5" in k]
        for isim in ind.STRATEJILER:
            kaynaklar[f"{isim} SAT (açığa satış, 5 gün)"] = [k["yonlu"] for k in tamam_sim
                                                              if k["strateji"] == isim and k["yon"] == "SAT"]
        kaynak = st.selectbox("Hangi sinyaller?", list(kaynaklar),
                              format_func=lambda a: f"{a} · {len(kaynaklar[a])} sonuç")
        c1, c2 = st.columns(2)
        sermaye = c1.number_input("Başlangıç sermayesi (TL)", 1000, 100_000_000, 100_000, step=10_000)
        pay = c2.slider("İşlem başına sermayenin %'si", 1, 100, bt.SIM_PAY)
        c3, c4 = st.columns(2)
        islem = c3.slider("İşlem sayısı", 10, 200, bt.SIM_ISLEM, step=5,
                          help="Günde ~1 işlemle 50 işlem ≈ 2,5 ay")
        kom = c4.number_input("Alış+satış komisyon/masraf (%)", 0.0, 2.0, bt.SIM_KOMISYON, step=0.05)
        g = kaynaklar[kaynak]
        if len(g) < bt.SIM_MIN:
            st.info(f"Bu seçim için {len(g)} sonuç var; simülasyon için en az {bt.SIM_MIN} gerekir.")
        else:
            r = bt.simulasyon(g, islem=islem, pay=pay, komisyon=kom)
            tl = lambda y: f"{sermaye * (1 + y / 100):,.0f} TL".replace(",", ".")
            m1, m2, m3 = st.columns(3)
            m1.metric("Kârla bitme olasılığı", f"%{r['kar_olasilik']:.0f}")
            m2.metric("Ortanca sonuç", tl(r["med"]), f"{r['med']:+.1f}%")
            m3.metric("Kötü senaryo (en kötü %5)", tl(r["kotu"]), f"{r['kotu']:+.1f}%")
            m4, m5, m6 = st.columns(3)
            m4.metric("İyi senaryo (en iyi %5)", tl(r["iyi"]), f"{r['iyi']:+.1f}%")
            m5.metric("En büyük düşüş", f"{r['dusus_med']:.1f}%", f"kötü senaryoda {r['dusus_kotu']:.1f}%",
                      delta_color="off")
            m6.metric("Arka arkaya kayıp", f"{r['seri_med']} işlem", f"kötü senaryoda {r['seri_kotu']}",
                      delta_color="off")
            kg = kiyas.get(kaynak, [])
            rk = bt.simulasyon(kg, islem=islem, pay=pay, komisyon=kom) if len(kg) >= bt.SIM_MIN else None
            if rk:
                fark = r["med"] - rk["med"]
                st.metric("Aynı paraları aynı günlerde BIST 100'e koysaydın (ortanca)", tl(rk["med"]),
                          f"sinyaller {fark:+.1f} puan {'önde' if fark > 0 else 'geride'}",
                          delta_color="normal" if fark > 0 else "inverse")
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
            x = np.arange(1, islem + 1)
            a1.fill_between(x, sermaye * (1 + r["yol"][0] / 100), sermaye * (1 + r["yol"][2] / 100),
                            color="tab:blue", alpha=.2, label="senaryoların %90'ı")
            a1.plot(x, sermaye * (1 + r["yol"][1] / 100), color="tab:blue", label="ortanca")
            if rk:
                a1.plot(x, sermaye * (1 + rk["yol"][1] / 100), color="gray", ls=":", label="BIST 100 (ortanca)")
            a1.axhline(sermaye, color="gray", lw=.8, ls="--")
            a1.set_title("Sermaye işlem işlem"); a1.set_xlabel("işlem"); a1.legend(fontsize=8)
            a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}b"))
            a2.hist(r["son"], bins=60, color="tab:green", alpha=.7)
            a2.axvline(0, color="red", lw=1)
            a2.set_title(f"{r['senaryo']:,} senaryonun sonucu".replace(",", ".")); a2.set_xlabel("toplam getiri %")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            if len(g) < bt.MIN_ORNEK:
                st.warning(f"Sadece {len(g)} gerçek sonuç var. Az veriyle simülasyon olduğundan iyi ya da kötü "
                           "görünebilir; sonuç sayısı arttıkça güvenilir olur.")
            st.caption("Varsayımlar: her işlemde sermayenin seçilen yüzdesi kullanılır, 5 gün sonra kapanışta çıkılır, "
                       "kâr/zarar sermayeye eklenir. Stop, kayma ve vergi hesaba katılmaz. SAT seçenekleri açığa satış "
                       "varsayar. Eğitim amaçlıdır, yatırım tavsiyesi değildir.")
    except Exception as e:
        st.caption(f"Simülasyon hesaplanamadı: {e}")

# --- Analiz
with sekme_analiz:
    if "kod" not in st.session_state:
        st.session_state.kod = "THYAO"
    sutunlar = st.columns(4)
    for i, h in enumerate(HIZLI):
        if sutunlar[i % 4].button(h, use_container_width=True):
            st.session_state.kod = h
    kod = st.text_input("Hisse kodu", key="kod", help="Örn. THYAO, ASELS. BIST için .IS gerekmez.")
    c1, c2 = st.columns(2)
    period = c1.selectbox("Dönem", ["6mo", "1y", "2y", "5y"], index=2)
    interval = c2.selectbox("Periyot", ["1d", "1h", "1wk"], index=0,
                            format_func={"1d": "Günlük", "1h": "Saatlik", "1wk": "Haftalık"}.get)
    if interval == "1h" and period not in ("6mo", "1y"):
        period = "1y"

    tam_kod = kod_duzelt(kod)
    if tam_kod:
        try:
            with st.spinner(f"{tam_kod} yükleniyor…"):
                df = ind.gostergeleri_ekle(tek_veri(tam_kod, period, interval), A)
        except Exception as e:
            st.error(f"{tam_kod} için veri alınamadı. Kodu kontrol et.\n\n{e}")
            st.stop()

        sinyaller, satirlar = {}, []
        for isim, fn in ind.STRATEJILER.items():
            s = np.asarray(fn(df, A))
            sinyaller[isim] = s
            _, stt = ind.backtest(df, s, A)
            idx = np.flatnonzero(s)
            son = ("AL" if s[idx[-1]] == 1 else "SAT", str(df.index[idx[-1]].date())) if len(idx) else ("—", "")
            satirlar.append({"Strateji": isim, "Son sinyal": son[0], "Tarih": son[1],
                             "İşlem": stt["Islem"], "Kazanma %": stt["Kazanma%"],
                             "Toplam %": stt["Toplam%"], "Al-tut %": stt["AlTut%"]})

        son = df.iloc[-1]
        degisim = 100 * (son["Close"] / df["Close"].iloc[-2] - 1)
        m1, m2, m3 = st.columns(3)
        m1.metric("Son fiyat", f"{son['Close']:.2f}", f"{degisim:+.2f}%")
        m2.metric("RSI", f"{son['RSI']:.0f}")
        m3.metric("Karma puan", f"{son['Karma_puan']:+.0f}")

        tablo = pd.DataFrame(satirlar)
        st.dataframe(tablo.style.map(renkle, subset=["Son sinyal"]),
                     hide_index=True, use_container_width=True)
        st.pyplot(grafik(df, sinyaller, f"{tam_kod} — Al/Sat sinyalleri"), use_container_width=True)
        st.caption(f"Veri: Yahoo Finance (BIST için yaklaşık 15 dk gecikmeli). "
                   f"{df.index[0].date()} → {df.index[-1].date()}")

# --- BIST Tarama
with sekme_tara:
    c1, c2 = st.columns(2)
    t_interval = c1.selectbox("Periyot ", ["1d", "1wk"], index=0,
                              format_func={"1d": "Günlük", "1wk": "Haftalık"}.get)
    son_bar = c2.selectbox("Sinyal penceresi", [1, 2, 3, 5, 10], index=0,
                           format_func=lambda n: "Son bar" if n == 1 else f"Son {n} bar")
    filtre = st.radio("Göster", ["Sinyal verenler", "Sadece AL", "Sadece SAT", "Tümü"], horizontal=True)

    if st.button("🔍 BIST 100'ü Tara", type="primary", use_container_width=True):
        kodlar = tuple(ind.bist_listesi())
        with st.spinner(f"{len(kodlar)} hisse taranıyor (15-40 sn)…"):
            veri = toplu_veri(kodlar, TARAMA_DONEMI[t_interval], t_interval)
        satirlar = []
        for k, d in veri.items():
            try:
                satirlar.append(ind.hisse_ozeti(k, d, son_bar, A))
            except Exception:
                pass
        st.session_state.tarama = (satirlar, len(kodlar) - len(veri))

    if "tarama" in st.session_state:
        satirlar, eksik = st.session_state.tarama
        t = pd.DataFrame(satirlar)
        if t.empty:
            st.warning("Veri alınamadı, biraz sonra tekrar dene.")
        else:
            sinyal_var = (t[["trend", "dip", "karma"]] != "").any(axis=1)
            if filtre == "Sinyal verenler":
                t = t[sinyal_var]
            elif filtre == "Sadece AL":
                t = t[(t[["trend", "dip", "karma"]] == "AL").any(axis=1)]
            elif filtre == "Sadece SAT":
                t = t[(t[["trend", "dip", "karma"]] == "SAT").any(axis=1)]
            t = t.reindex(t["Puan"].abs().sort_values(ascending=False).index)
            t = t.rename(columns={"Ozet": "Özet", "Degisim%": "Değişim %", "trend": "Trend",
                                  "dip": "Dip", "karma": "Karma"})
            al = int((t["Özet"] == "AL").sum())
            sat = int((t["Özet"] == "SAT").sum())
            st.success(f"{len(satirlar)} hisse tarandı · {len(t)} gösteriliyor · {al} AL · {sat} SAT"
                       + (f" · {eksik} hissenin verisi gelmedi" if eksik else ""))
            st.dataframe(t.style.map(renkle, subset=["Özet", "Trend", "Dip", "Karma"]),
                         hide_index=True, use_container_width=True, height=min(38 * (len(t) + 1), 700))
            st.caption("Grafik için hisse kodunu Analiz sekmesine yaz.")

st.divider()
st.caption("Eğitim amaçlıdır, yatırım tavsiyesi değildir. Sinyaller Telegram'a ayrıca buluttan gelir.")
