"""
Haftalık deney — GitHub Actions'ta çalışır (hafta sonu).

Amaç: "Hangi AL kuralı gerçekten işe yarıyor?" sorusunu para yatırmadan cevaplamak.

1) Geçmiş testi: BIST 100 hisselerinin son 3 yıllık günlük verisiyle yüzlerce AL kuralını dener
   (giriş = sinyal günü kapanışı, çıkış = N gün sonra kapanış ya da ATR stop).
   Veri ikiye bölünür: ilk %60'ta en iyi kurallar seçilir, son %40'ta (kuralın hiç görmediği
   dönemde) tekrar test edilir. İki dönemde de piyasayı yenen kurallar "izlemeye" alınır.
2) İleri test: izlemedeki kural, seçildiği günden SONRA gelen gerçek piyasa verisiyle ölçülür.
   Yeterli sonuç gelir ve şartları sağlarsa Telegram'a "🟢 KULLANILABİLİR" mesajı gider.

Her işlemde %0,2 komisyon düşülür. Günde en fazla 5 hisse (skora göre) alınmış sayılır.
Not: bugünkü BIST 100 listesiyle geriye bakıldığı için sonuçlar biraz iyimser olabilir
(o dönemde endeksten düşen hisseler listede yok); ileri test bu yüzden şart.
Eğitim amaçlıdır, yatırım tavsiyesi değildir.
"""
import itertools
import json
import os
import statistics as st
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import al_sat_indikatoru as ind

KLASOR = os.path.dirname(os.path.abspath(__file__))
DURUM_DOSYASI = os.path.join(KLASOR, "deney_durum.json")
RAPOR_DOSYASI = os.path.join(KLASOR, "deney_rapor.txt")
TR = timezone(timedelta(hours=3))

KOMISYON = 0.2        # % (alış+satış)
GUNLUK_EN_FAZLA = 5   # günde en fazla kaç hisse
EGITIM_ORAN = 0.6     # verinin ilk %60'ı kural seçmek için
IZLEME_EN_FAZLA = 3   # aynı anda izlenecek en fazla kural
ILERI_MIN = 30        # ileri testte karar için en az işlem
REJIM_MIN = 5         # yükselen ve düşen piyasadan en az bu kadar farklı işlem günü

KAYNAKLAR = {
    "kapanis":      "karma puan ≥4, RSI<70, gün içi konum ≥%60, fiyat EMA20 üstünde (şu anki kapanış kuralı)",
    "kapanis_rsi60": "karma puan ≥4, RSI<60, gün içi konum ≥%60, fiyat EMA20 üstünde",
    "karma_p5":     "karma puan 5 (tam puan), gün içi konum ≥%60",
    "guclu_kapanis": "günün tepesine yakın kapanış (≥%80), hacim ortalamanın 1,5 katı, EMA20 üstü, RSI<70",
    "trend":        "trend stratejisi AL sinyali",
    "dip":          "dip stratejisi AL sinyali",
    "dip_trendde":  "dip stratejisi AL sinyali + fiyat 200 günlük ortalamanın üstünde",
    "karma":        "karma stratejisi AL sinyali",
}
PIYASA = {"hepsi": "piyasa filtresi yok", "guclu": "sadece BIST 100 50 günlük ortalamanın üstündeyken"}
HACIM = {"yok": "", "h12": "hacim ortalamanın ≥1,2 katı"}
STOP = {0.0: "stop yok", 1.5: "1,5 ATR stop", 2.0: "2 ATR stop"}
TUTMA = (3, 5, 10)


def simdi():
    return datetime.now(TR)


# ------------------------------------------------------------- veri
def veri_al():
    kodlar = [k + ".IS" if not k.endswith(".IS") else k for k in ind.bist_listesi()]
    import time
    import yfinance as yf
    hisseler = ind.toplu_veri_yukle(kodlar, "3y", "1d")
    eksik = [k for k in kodlar if k not in hisseler]
    if eksik:  # ara sıra "database is locked" gibi hatalar olur: bir kez daha dene
        time.sleep(5)
        hisseler.update(ind.toplu_veri_yukle(eksik, "3y", "1d"))
    endeks = None
    for _ in range(3):
        try:
            e = yf.download("XU100.IS", period="3y", interval="1d", auto_adjust=True, progress=False)
            if isinstance(e.columns, pd.MultiIndex):
                e.columns = e.columns.get_level_values(0)
            e = e.dropna(subset=["Close"])
            if len(e) > 300:
                endeks = e
                break
        except Exception as ex:
            print(f"Endeks alınamadı: {ex}")
        time.sleep(5)
    return hisseler, endeks


def olay_tablosu(hisseler, endeks):
    """Her hisse-gün için özellikler ve ileriye dönük sonuçlar (tutma süresi × stop)."""
    a = ind.AYARLAR
    ec = endeks["Close"]
    piyasa_guclu = (ec > ec.ewm(span=50, adjust=False).mean())
    parcalar = []
    for kod, ham in hisseler.items():
        try:
            df = ind.gostergeleri_ekle(ham, a)
            if len(df) < 260:
                continue
            p = ind.karma_puan(df, a)
            df["Karma_puan"] = p
            sig = {isim: np.asarray(fn(df, a)) for isim, fn in ind.STRATEJILER.items()}
            aralik = (df["High"] - df["Low"]).replace(0, np.nan)
            guc = ((df["Close"] - df["Low"]) / aralik).fillna(0.5)
            hacim = (df["Volume"] / df["Hacim_ort"]).replace([np.inf, -np.inf], np.nan).fillna(0)
            t = pd.DataFrame({
                "kod": kod.replace(".IS", ""), "tarih": df.index, "c": df["Close"].values,
                "p": p.values, "rsi": df["RSI"].values, "guc": guc.values, "hacim": hacim.values,
                "ema20": df["EMA_kisa"].values, "ema200": df["EMA200"].values, "atr": df["ATR"].values,
                "trend": sig["trend"], "dip": sig["dip"], "karma": sig["karma"]})
            t["al_say"] = (t[["trend", "dip", "karma"]] == 1).sum(axis=1)
            t["skor"] = t["p"] + 3 * (t["guc"] - 0.5) + 0.5 * t["hacim"].clip(upper=3) + t["al_say"]
            t["piyasa_guclu"] = piyasa_guclu.reindex(df.index).ffill().fillna(False).astype(bool).values
            c, o, lo = df["Close"].values, df["Open"].values, df["Low"].values
            idx = ec.reindex(df.index).ffill().values
            n = len(df)
            for h in TUTMA:
                cik_tarih = np.full(n, None, dtype=object)
                cik_tarih[:n - h] = [str(x.date()) for x in df.index[h:]]
                t[f"cikis_{h}"] = cik_tarih
                e_ret = np.full(n, np.nan)
                e_ret[:n - h] = idx[h:] / idx[:n - h] - 1
                t[f"e_{h}"] = 100 * e_ret
                for k in STOP:
                    ret = np.full(n, np.nan)
                    for i in range(n - h):
                        giris = c[i]
                        cikis = c[i + h]
                        if k > 0 and np.isfinite(df["ATR"].values[i]):
                            stop = giris - k * df["ATR"].values[i]
                            for j in range(i + 1, i + h + 1):
                                if lo[j] <= stop:
                                    cikis = o[j] if o[j] < stop else stop
                                    break
                        ret[i] = cikis / giris - 1
                    t[f"r_{h}_{k}"] = 100 * ret - KOMISYON
            parcalar.append(t.iloc[200:])  # ilk 200 gün göstergeler oturmadı
        except Exception as ex:
            print(f"{kod}: atlandı ({ex})")
    return pd.concat(parcalar, ignore_index=True) if parcalar else pd.DataFrame()


# ------------------------------------------------------------- kurallar
def maske(t, kaynak, piyasa, hacim):
    m = {
        "kapanis": (t.p >= 4) & (t.rsi < 70) & (t.guc >= 0.6) & (t.c > t.ema20),
        "kapanis_rsi60": (t.p >= 4) & (t.rsi < 60) & (t.guc >= 0.6) & (t.c > t.ema20),
        "karma_p5": (t.p >= 5) & (t.guc >= 0.6),
        "guclu_kapanis": (t.guc >= 0.8) & (t.hacim >= 1.5) & (t.c > t.ema20) & (t.rsi < 70),
        "trend": t.trend == 1,
        "dip": t.dip == 1,
        "dip_trendde": (t.dip == 1) & (t.c > t.ema200),
        "karma": t.karma == 1,
    }[kaynak]
    if piyasa == "guclu":
        m &= t.piyasa_guclu
    if hacim == "h12":
        m &= t.hacim >= 1.2
    return m


def kural_id(kaynak, piyasa, hacim, stop, tutma):
    return f"{kaynak}|{piyasa}|{hacim}|{stop}|{tutma}"


def kural_aciklama(kid):
    kaynak, piyasa, hacim, stop, tutma = kid.split("|")
    parca = [KAYNAKLAR[kaynak], PIYASA[piyasa], HACIM[hacim], STOP[float(stop)],
             f"{tutma} işlem günü sonra kapanışta sat"]
    return " · ".join(x for x in parca if x)


def islemler(t, kid):
    kaynak, piyasa, hacim, stop, tutma = kid.split("|")
    h = int(tutma)
    s = t[maske(t, kaynak, piyasa, hacim)]
    s = s[s[f"r_{h}_{float(stop)}"].notna() & s[f"e_{h}"].notna()]
    s = s.sort_values("skor", ascending=False).groupby("tarih").head(GUNLUK_EN_FAZLA)
    return pd.DataFrame({"tarih": s["tarih"], "kod": s["kod"], "ret": s[f"r_{h}_{float(stop)}"],
                         "endeks": s[f"e_{h}"], "fark": s[f"r_{h}_{float(stop)}"] - s[f"e_{h}"]})


def olc(i):
    if len(i) == 0:
        return None
    f = i["fark"]
    yuk, dus = i[i.endeks > 0], i[i.endeks < 0]
    return {"n": int(len(i)), "gun": int(i.tarih.nunique()),
            "isabet": float(100 * (i.ret > 0).mean()), "ort": float(i.ret.mean()), "med": float(i.ret.median()),
            "fort": float(f.mean()), "fmed": float(f.median()), "yenen": float(100 * (f > 0).mean()),
            "t": float(f.mean() / (f.std() or 1) * np.sqrt(len(f))),
            "yuk_gun": int(yuk.tarih.nunique()), "dus_gun": int(dus.tarih.nunique()),
            "yuk_fort": float(yuk.fark.mean()) if len(yuk) else None,
            "dus_fort": float(dus.fark.mean()) if len(dus) else None}


def gecmis_gecti(s, n_min, yenen_min):
    return bool(s and s["n"] >= n_min and s["fort"] > 0 and s["fmed"] > 0 and s["yenen"] >= yenen_min
                and s["yuk_gun"] >= REJIM_MIN and s["dus_gun"] >= REJIM_MIN
                and (s["yuk_fort"] or 0) > 0 and (s["dus_fort"] or 0) > 0)


def ileri_hazir(s):
    return bool(s and s["n"] >= ILERI_MIN and s["isabet"] >= 55 and s["med"] > 0 and s["fort"] > 0
                and s["fmed"] > 0 and s["yenen"] >= 55 and s["yuk_gun"] >= REJIM_MIN and s["dus_gun"] >= REJIM_MIN
                and (s["yuk_fort"] or 0) > 0 and (s["dus_fort"] or 0) > 0)


def ileri_basarisiz(s):
    return bool(s and s["n"] >= ILERI_MIN and (s["fort"] < 0 or s["fmed"] < 0))


# ------------------------------------------------------------- ana akış
def durum_yukle():
    if os.path.exists(DURUM_DOSYASI):
        with open(DURUM_DOSYASI, encoding="utf-8") as f:
            return json.load(f)
    return {"izlenen": [], "elenen": [], "kullanilabilir": [], "gecmis": []}


def durum_kaydet(d):
    with open(DURUM_DOSYASI, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def kisa(s):
    if not s:
        return "sonuç yok"
    return (f"{s['n']} işlem · isabet %{s['isabet']:.0f} · ortalama {s['ort']:+.2f}% · "
            f"piyasaya göre ortalama {s['fort']:+.2f}% / ortanca {s['fmed']:+.2f}% · piyasayı yenen %{s['yenen']:.0f}")


def calis(t, d, bugun=None):
    bugun = bugun or str(simdi().date())
    tarihler = np.sort(t["tarih"].unique())
    kesim = tarihler[int(len(tarihler) * EGITIM_ORAN)]
    egitim, test = t[t.tarih < kesim], t[t.tarih >= kesim]

    # 1) geçmiş testi
    sonuc = []
    for kaynak, piyasa, hacim, stop, tutma in itertools.product(KAYNAKLAR, PIYASA, HACIM, STOP, TUTMA):
        kid = kural_id(kaynak, piyasa, hacim, stop, tutma)
        se, stt = olc(islemler(egitim, kid)), olc(islemler(test, kid))
        sonuc.append({"id": kid, "egitim": se, "test": stt})
    adaylar = [r for r in sonuc if r["egitim"] and r["egitim"]["n"] >= 100
               and r["egitim"]["fort"] > 0 and r["egitim"]["fmed"] > 0]
    adaylar.sort(key=lambda r: -r["egitim"]["t"])
    secilen = adaylar[:10]
    gecen = [r for r in secilen if gecmis_gecti(r["test"], 60, 52)]

    # 2) izleme listesi
    izlenen_idler = {k["id"] for k in d["izlenen"]} | {k["id"] for k in d["elenen"]} | \
                    {k["id"] for k in d["kullanilabilir"]}
    yeni = []
    kaynaklar = {k["id"].split("|")[0] for k in d["izlenen"]}
    for r in gecen:
        if len(d["izlenen"]) >= IZLEME_EN_FAZLA:
            break
        kaynak = r["id"].split("|")[0]
        if r["id"] not in izlenen_idler and kaynak not in kaynaklar:  # aynı kuralın benzerlerini alma
            kaynaklar.add(kaynak)
            d["izlenen"].append({"id": r["id"], "secim": bugun, "egitim": r["egitim"], "test": r["test"]})
            yeni.append(r["id"])

    # 3) ileri test
    haber, elenen_bu = [], []
    for k in list(d["izlenen"]):
        tum = islemler(t, k["id"])
        ileri = tum[tum.tarih.astype(str) > k["secim"]]
        s = olc(ileri)
        k["ileri"] = s
        if ileri_hazir(s):
            d["izlenen"].remove(k)
            d["kullanilabilir"].append({**k, "onay": bugun})
            haber.append(k)
        elif ileri_basarisiz(s):
            d["izlenen"].remove(k)
            d["elenen"].append({**k, "elendi": bugun})
            elenen_bu.append(k)

    d["gecmis"].append({"tarih": bugun, "denenen": len(sonuc), "egitimde_iyi": len(adaylar),
                        "testte_gecen": len(gecen), "izlenen": len(d["izlenen"]),
                        "kullanilabilir": len(d["kullanilabilir"]), "veri": f"{tarihler[0]} – {tarihler[-1]}"})
    d["gecmis"] = d["gecmis"][-60:]
    d["son"] = {"tarih": bugun, "kesim": str(pd.Timestamp(kesim).date()),
                "ilk10": [{"id": r["id"], "egitim": r["egitim"], "test": r["test"]} for r in secilen]}
    return sonuc, secilen, gecen, yeni, haber, elenen_bu, kesim, tarihler


def mesaj(d, sonuc, secilen, gecen, yeni, haber, elenen_bu, kesim, tarihler):
    m = ["🧪 Haftalık deney", f"🕒 {simdi():%d.%m.%Y %H:%M}", "",
         f"{len(sonuc)} farklı AL kuralı denendi ({pd.Timestamp(tarihler[0]):%m.%Y} – {pd.Timestamp(tarihler[-1]):%m.%Y}).",
         f"Seçim dönemi: {pd.Timestamp(kesim):%d.%m.%Y} öncesi · kontrol dönemi: sonrası.",
         f"Seçim döneminde en iyi 10 kuraldan {len(gecen)} tanesi kontrol döneminde de piyasayı yendi."]
    for k in haber:
        m += ["", "🟢🟢 KULLANILABİLİR KURAL 🟢🟢", kural_aciklama(k["id"]),
              f"İleri test ({k['secim']} sonrası, gerçek piyasa): {kisa(k['ileri'])}",
              "Başlarken: küçük tutar, her işlemde stop, işlem başına sermayenin en fazla %1-2'si risk."]
    for k in elenen_bu:
        m += ["", "❌ Elendi (ileri testte piyasayı yenemedi):", kural_aciklama(k["id"]), kisa(k["ileri"])]
    if d["izlenen"]:
        m += ["", "👀 İzlemedeki kurallar (ileri test sürüyor)"]
        for k in d["izlenen"]:
            s = k.get("ileri")
            m.append(f"• {kural_aciklama(k['id'])}")
            m.append(f"   geçmiş (kontrol dönemi): {kisa(k['test'])}")
            m.append(f"   ileri test: {(s or {}).get('n', 0)}/{ILERI_MIN} işlem" + (f" · {kisa(s)}" if s else ""))
    else:
        m += ["", "👀 Şu an izlemede kural yok (geçmişte tutarlı biçimde piyasayı yenen kural bulunamadı)."]
    if d["kullanilabilir"] and not haber:
        m += ["", "🟢 Daha önce onaylanan kural(lar):"] + [f"• {kural_aciklama(k['id'])}" for k in d["kullanilabilir"]]
    if not haber:
        m += ["", "Henüz \"kullanılabilir\" diyebileceğim bir kural yok. Olunca ayrıca haber vereceğim."]
    m += ["", "Kullanılabilir demem için: ileri testte en az 30 işlem, isabet ≥%55, ortalama ve ortanca "
              "piyasayı yenmeli, piyasayı yenen ≥%55, hem yükselen hem düşen piyasada işe yaramalı.",
          "Eğitim amaçlıdır, yatırım tavsiyesi değildir."]
    return "\n".join(m)[:4000]


def rapor(sonuc, secilen, kesim):
    satir = [f"Deney raporu {simdi():%d.%m.%Y %H:%M} · kesim {pd.Timestamp(kesim).date()}", ""]
    satir.append("Seçim döneminde en iyi 10 kural ve kontrol dönemi sonuçları:")
    for r in secilen:
        satir += [f"- {r['id']}  ({kural_aciklama(r['id'])})", f"    seçim: {kisa(r['egitim'])}",
                  f"    kontrol: {kisa(r['test'])}"]
    satir += ["", "Tüm kurallar (kontrol dönemi, piyasaya göre ortalamaya göre):"]
    for r in sorted(sonuc, key=lambda r: -(r["test"] or {}).get("fort", -99)):
        satir.append(f"{r['id']:40s} seçim: {kisa(r['egitim'])}\n{'':40s} kontrol: {kisa(r['test'])}")
    return "\n".join(satir)


def main():
    import bulut_tarama as bt
    token, chat_id = os.environ.get("TELEGRAM_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
    hisseler, endeks = veri_al()
    if endeks is None or len(hisseler) < 50:
        print(f"Veri eksik: {len(hisseler)} hisse, endeks {'yok' if endeks is None else 'var'}")
        sys.exit(1)
    t = olay_tablosu(hisseler, endeks)
    d = durum_yukle()
    sonuc = calis(t, d)
    metin = mesaj(d, *sonuc)
    print(metin)
    with open(RAPOR_DOSYASI, "w", encoding="utf-8") as f:
        f.write(rapor(sonuc[0], sonuc[1], sonuc[6]))
    durum_kaydet(d)
    if token and chat_id and os.environ.get("SESSIZ") != "true":
        bt.gonder(metin, token, chat_id)


if __name__ == "__main__":
    main()
