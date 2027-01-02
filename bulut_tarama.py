"""
Bulut tarama — GitHub Actions üzerinde çalışır, bilgisayar açık olmak zorunda değil.

Normal çalışma (seans boyunca):
- BIST 100'ü tarar, YENİ çıkan AL/SAT sinyallerini Telegram'a "ön sinyal" olarak gönderir.
- BIST 100 50 günlük ortalamasının altındaysa AL sinyallerine "piyasa zayıf" uyarısı ekler.
- 18:15'ten sonra o günün sinyallerinden kapanışta TEYİT EDİLENLERİ ayrıca gönderir.
- Her sinyali kaydeder; 5 işlem günü sonra sonucunu ve piyasaya göre farkını hesaplar.
- Her Cuma 17:00'den sonra haftalık karne gönderir.

Kapanış çalışması (MOD=kapanis, hafta içi ~17:47):
- Kapanışa doğru güçlü görünen AL/SAT adaylarını puanlayıp en iyi 5'er tanesini gönderir.
- Bunların ertesi gün ve 5 gün sonraki sonuçları ayrıca ölçülür.

Kayıtlar gorulen.json dosyasında tutulur.
Gerekli GitHub Secrets: TELEGRAM_TOKEN, TELEGRAM_CHAT_ID (isteğe bağlı: PORTFOY)
Bu bir eğitim aracıdır, yatırım tavsiyesi değildir.
"""
import json
import os
import statistics as st
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np

import al_sat_indikatoru as ind

KLASOR = os.path.dirname(os.path.abspath(__file__))
GORULEN_DOSYASI = os.path.join(KLASOR, "gorulen.json")
TR = timezone(timedelta(hours=3))
SONUC_BAR = 5            # sonucu kaç işlem günü sonra ölç
MIN_ORNEK = 30           # karar için en az sonuç
MIN_REJIM = 5            # hem yükselen hem düşen piyasadan en az bu kadar farklı sinyal günü
KAYIT_GUN = 180          # kayıtları kaç gün sakla
KAPANIS_HEDEF = (17, 47)  # kapanış adaylarının gönderileceği saat
KAPANIS_SON = (17, 57)    # bundan sonra kapanış mesajı gönderilmez (geç kalındı)
TEYIT_SAAT = (18, 15)     # kapanış teyidi bu saatten sonra
KAPANIS_ADET = 5          # yön başına en fazla aday
SIM_SENARYO = 10000       # simülasyon senaryo sayısı
SIM_ISLEM = 50            # bir senaryodaki işlem sayısı
SIM_PAY = 10              # işlem başına sermayenin yüzde kaçı
SIM_KOMISYON = 0.2        # alış+satış toplam komisyon/masraf (%)
SIM_MIN = 10              # simülasyon için en az gerçek sonuç


def simdi():
    return datetime.now(TR)


def gonder(mesaj, token, chat_id, deneme=4):
    """Telegram'a gönderir; bağlantı koparsa birkaç kez yeniden dener. Başarılıysa True."""
    for i in range(deneme):
        try:
            ind.telegram_gonder(mesaj, token, chat_id, zaman_asimi=20)
            return True
        except Exception as e:
            print(f"Telegram gönderilemedi ({i + 1}/{deneme}): {e}")
            if i < deneme - 1:
                time.sleep(5 * (i + 1))
    return False


# ------------------------------------------------------------- tarama
def tara(kodlar, interval="1d"):
    """Dönüş: (son barda sinyaller, {kod: (df, {strateji: sinyal dizisi})}, alınan hisse sayısı)"""
    a = ind.AYARLAR
    veri = ind.toplu_veri_yukle(kodlar, "1y", interval)
    sinyaller, hesap = [], {}
    for kod, ham in veri.items():
        try:
            df = ind.gostergeleri_ekle(ham, a)
            diziler = {isim: np.asarray(fn(df, a)) for isim, fn in ind.STRATEJILER.items()}
            k = kod.replace(".IS", "")
            hesap[k] = (df, diziler)
            for isim, s in diziler.items():
                if s[-1] != 0:
                    sinyaller.append({"kod": k, "strateji": isim,
                                      "yon": "AL" if s[-1] == 1 else "SAT",
                                      "tarih": str(df.index[-1].date()),
                                      "fiyat": round(float(df["Close"].iloc[-1]), 2)})
        except Exception:
            pass
    return sinyaller, hesap, len(veri)


def endeks_yukle():
    """BIST 100 endeksi kapanışları (tarih metni -> kapanış). Alınamazsa boş sözlük."""
    try:
        import pandas as pd
        import yfinance as yf
        df = yf.download("XU100.IS", period="1y", interval="1d", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        c = df["Close"].dropna()
        return {str(t.date()): float(v) for t, v in c.items()}
    except Exception as e:
        print("Endeks alınamadı:", e)
        return {}


def piyasa_durumu(endeks, tarih=None):
    """'guclu' (BIST 100 50 günlük ortalamanın üstünde), 'zayif' ya da None (veri yok).
    tarih verilirse yalnızca o güne kadarki veriye bakar."""
    if tarih is not None and tarih not in endeks:
        return None
    degerler = [endeks[t] for t in sorted(endeks) if tarih is None or t <= tarih]
    if len(degerler) < 60:
        return None
    ema = degerler[0]
    alfa = 2 / (50 + 1)
    for v in degerler[1:]:
        ema = alfa * v + (1 - alfa) * ema
    return "guclu" if degerler[-1] > ema else "zayif"


def piyasa_doldur(kayit, endeks):
    """Piyasa durumu yazılmamış eski kayıtları, sinyal gününün endeks kapanışına göre tamamlar."""
    bugun, bulunan = str(simdi().date()), {}
    for k in kayit:
        t = k["tarih"]
        if k.get("piyasa") or t >= bugun:
            continue
        if t not in bulunan:
            bulunan[t] = piyasa_durumu(endeks, t)
        if bulunan[t]:
            k["piyasa"] = bulunan[t]


def endeks_ekle(kayit, endeks, getiri="yonlu", t0="tarih", t1="sonuc_tarih", onek=""):
    """Sonuçlanmış kayıtlara aynı dönemdeki BIST 100 değişimini ve piyasaya göre farkı yazar."""
    for k in kayit:
        if getiri not in k or (onek + "fark") in k:
            continue
        e0, e1 = endeks.get(k[t0]), endeks.get(k.get(t1, ""))
        if not e0 or not e1:
            continue
        ed = 100 * (e1 / e0 - 1)
        k[onek + "endeks"] = round(ed, 2)
        k[onek + "fark"] = round(k[getiri] - (ed if k["yon"] == "AL" else -ed), 2)


# ------------------------------------------------------------- kayıt dosyası
def durum_yukle():
    """Kayıt dosyasını okur. Dosya yoksa boş başlar; VAR ama okunamıyorsa durur
    (boş kayıtla devam edip karneyi ve sinyal geçmişini bozmamak için)."""
    if not os.path.exists(GORULEN_DOSYASI):
        d = {}
    else:
        with open(GORULEN_DOSYASI, encoding="utf-8") as f:
            d = json.load(f)  # bozuksa hata verir; çağıran taraf turu atlar
    if isinstance(d, list):  # eski biçim: yalnızca görülen listesi
        d = {"gorulen": d}
    for alan, bos in (("gorulen", []), ("kayit", []), ("kapanis", []),
                      ("son_ozet", ""), ("son_teyit", ""), ("son_kapanis", "")):
        d.setdefault(alan, bos)
    return d


def durum_kaydet(d):
    bugun = simdi().date()
    g_sinir = str(bugun - timedelta(days=10))
    d["gorulen"] = [list(x) for x in sorted({tuple(x) for x in d["gorulen"] if x[3] >= g_sinir})]
    k_sinir = str(bugun - timedelta(days=KAYIT_GUN))
    d["kayit"] = [k for k in d["kayit"] if k["tarih"] >= k_sinir]
    d["kapanis"] = [k for k in d["kapanis"] if k["tarih"] >= k_sinir]
    with open(GORULEN_DOSYASI, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=0)


# ------------------------------------------------------------- sonuçları doldur
def sonuclari_doldur(kayit, hesap):
    """5 işlem günü dolan kayıtların sonucunu yazar."""
    biten = []
    for k in kayit:
        if k.get("durum") or k["kod"] not in hesap:
            continue
        df, diziler = hesap[k["kod"]]
        tarihler = [str(t.date()) for t in df.index]
        if k["tarih"] not in tarihler:
            continue
        i = tarihler.index(k["tarih"])
        if len(df) <= i + SONUC_BAR:
            continue
        beklenen = 1 if k["yon"] == "AL" else -1
        if diziler[k["strateji"]][i] != beklenen:  # gün içinde çıkıp kapanışta kaybolmuş
            k["durum"] = "iptal"
            biten.append(k)
            continue
        p0, p5 = float(df["Close"].iloc[i]), float(df["Close"].iloc[i + SONUC_BAR])
        degisim = 100 * (p5 / p0 - 1)
        yonlu = degisim if k["yon"] == "AL" else -degisim
        k.update({"durum": "tamam", "kapanis": round(p0, 2), "sonuc_tarih": tarihler[i + SONUC_BAR],
                  "sonuc_fiyat": round(p5, 2), "degisim": round(degisim, 2),
                  "yonlu": round(yonlu, 2), "dogru": yonlu > 0})
        biten.append(k)
    return biten


def kapanis_sonuclari(kayit, hesap):
    """Kapanış adaylarının ertesi gün (g1) ve 5 gün (g5) sonraki sonuçları; giriş = o günün kapanışı."""
    for k in kayit:
        if k.get("durum") or k["kod"] not in hesap:
            continue
        df, _ = hesap[k["kod"]]
        tarihler = [str(t.date()) for t in df.index]
        if k["tarih"] not in tarihler:
            continue
        i = tarihler.index(k["tarih"])
        p0 = float(df["Close"].iloc[i])
        isaret = 1 if k["yon"] == "AL" else -1
        if "g1" not in k and len(df) > i + 1:
            g1 = isaret * 100 * (float(df["Close"].iloc[i + 1]) / p0 - 1)
            k.update({"kapanis": round(p0, 2), "g1_tarih": tarihler[i + 1], "g1": round(g1, 2)})
        if len(df) > i + SONUC_BAR:
            g5 = isaret * 100 * (float(df["Close"].iloc[i + SONUC_BAR]) / p0 - 1)
            k.update({"durum": "tamam", "g5_tarih": tarihler[i + SONUC_BAR], "g5": round(g5, 2)})


# ------------------------------------------------------------- kapanış adayları
def kapanis_adaylari(hesap, sadece_bugun=True):
    """Kapanışa doğru güçlü görünen AL ve SAT adayları, puana göre sıralı."""
    bugun = str(simdi().date())
    al, sat = [], []
    for kod, (df, diziler) in hesap.items():
        try:
            if sadece_bugun and str(df.index[-1].date()) != bugun:
                continue
            r = df.iloc[-1]
            p = int(r["Karma_puan"])
            aralik = float(r["High"] - r["Low"])
            guc = float(r["Close"] - r["Low"]) / aralik if aralik > 0 else 0.5  # gün içi konum
            hacim = float(r["Volume"] / r["Hacim_ort"]) if r["Hacim_ort"] > 0 else 0.0
            al_sig = [s for s, d in diziler.items() if d[-1] == 1]
            sat_sig = [s for s, d in diziler.items() if d[-1] == -1]
            ortak = {"kod": kod, "fiyat": round(float(r["Close"]), 2), "puan": p,
                     "guc": round(guc, 2), "hacim": round(hacim, 2), "rsi": round(float(r["RSI"]), 1)}
            if p >= 4 and r["RSI"] < 70 and guc >= 0.6 and r["Close"] > r["EMA_kisa"]:
                skor = p + 3 * (guc - 0.5) + 0.5 * min(hacim, 3) + len(al_sig)
                al.append({**ortak, "yon": "AL", "skor": round(skor, 2), "sinyal": al_sig})
            elif p <= -4 and r["RSI"] > 30 and guc <= 0.4 and r["Close"] < r["EMA_kisa"]:
                skor = -p + 3 * (0.5 - guc) + 0.5 * min(hacim, 3) + len(sat_sig)
                sat.append({**ortak, "yon": "SAT", "skor": round(skor, 2), "sinyal": sat_sig})
        except Exception:
            pass
    al.sort(key=lambda x: -x["skor"])
    sat.sort(key=lambda x: -x["skor"])
    return al[:KAPANIS_ADET], sat[:KAPANIS_ADET]


def kapanis_mesaji(al, sat, piyasa, baslik, kotu=frozenset()):
    m = [baslik, f"🕒 {simdi():%d.%m.%Y %H:%M} · fiyatlar ~15 dk gecikmeli",
         "Kapanışa kadar değişebilir. Kapanış seansında (18:00-18:10) kapanış fiyatından işlem yapılabilir."]
    if piyasa == "zayif":
        m.append("⚠️ Piyasa zayıf: BIST 100, 50 günlük ortalamasının altında. AL adaylarında dikkat.")
    satir = lambda x: (f"{x['kod']:7s} {x['fiyat']:>9.2f} · puan {x['puan']:+d} · hacim {x['hacim']:.1f}x"
                       f" · gün içi konum %{x['guc'] * 100:.0f}"
                       + (f" · sinyal: {', '.join(n + (' ❌' if (n, x['yon']) in kotu else '') for n in x['sinyal'])}"
                          if x["sinyal"] else ""))
    m += ["", "🟢 AL adayları"] + ([satir(x) for x in al] or ["(uygun aday yok)"])
    m += ["", "🔴 SAT adayları"] + ([satir(x) for x in sat] or ["(uygun aday yok)"])
    if any((n, x["yon"]) in kotu for x in al + sat for n in x["sinyal"]):
        m += ["", "❌ Bu strateji ve yön karnede başarısız (şimdilik güvenme)."]
    m += ["", "Puan: karma puan (-5..+5). Gün içi konum: fiyatın günün dibine (%0) ve tepesine (%100) göre yeri.",
          "Sonuçları ertesi gün ve 5 gün sonra ölçülüp Cuma karnesinde gösterilir.",
          "Eğitim amaçlıdır, yatırım tavsiyesi değildir."]
    return "\n".join(m)[:4000]


# ------------------------------------------------------------- kapanış teyidi
def teyit_mesaji(kayit, hesap, piyasa=None):
    """Bugün gün içinde verilen sinyallerden kapanışta hâlâ geçerli olanlar."""
    bugun = str(simdi().date())
    teyitli, kaybolan = [], 0
    for k in kayit:
        if k["tarih"] != bugun or k["kod"] not in hesap or "teyit" in k:
            continue
        df, diziler = hesap[k["kod"]]
        if str(df.index[-1].date()) != bugun:
            continue
        beklenen = 1 if k["yon"] == "AL" else -1
        k["teyit"] = bool(diziler[k["strateji"]][-1] == beklenen)
        if k["teyit"]:
            teyitli.append({**k, "fiyat": round(float(df["Close"].iloc[-1]), 2)})
        else:
            kaybolan += 1
    if not teyitli and not kaybolan:
        return None
    m = mesaj_yap(teyitli, f"✅ Kapanışta teyit edilen sinyaller ({len(teyitli)})",
                                piyasa, basarisizlar(kayit)) if teyitli \
        else f"✅ Kapanış teyidi\n🕒 {simdi():%d.%m.%Y %H:%M}\n\nBugünkü sinyallerin hiçbiri kapanışta geçerli kalmadı."
    return m + f"\n\nGün içinde çıkıp kapanışta kaybolan: {kaybolan}"


# ------------------------------------------------------------- değerlendirme
def istatistik(grup, getiri="yonlu", fark="fark", endeks="endeks"):
    t = [k for k in grup if getiri in k]
    if not t:
        return None
    y = [k[getiri] for k in t]
    f = [k[fark] for k in t if fark in k]
    yuk = [k for k in t if k.get(endeks, 0) > 0]
    dus = [k for k in t if k.get(endeks, 0) < 0]
    return {"n": len(t), "isabet": 100 * sum(v > 0 for v in y) / len(y), "ort": st.mean(y), "med": st.median(y),
            "fmed": st.median(f) if f else None, "fort": st.mean(f) if f else None, "yenen": 100 * sum(v > 0 for v in f) / len(f) if f else None,
            "yuk_gun": len({k["tarih"] for k in yuk}), "dus_gun": len({k["tarih"] for k in dus}),
            "yuk_med": st.median(k[getiri] for k in yuk) if yuk else None,
            "dus_med": st.median(k[getiri] for k in dus) if dus else None}


def karar(s):
    if s is None or s["n"] < MIN_ORNEK:
        return f"⏳ henüz az veri ({s['n'] if s else 0}/{MIN_ORNEK})"
    iyi = s["isabet"] >= 55 and s["med"] > 0 and (s["fmed"] or 0) > 0 and (s["yenen"] or 0) >= 55
    kotu = s["isabet"] < 45 or (s["fmed"] is not None and s["fmed"] < 0)
    if iyi:
        if s["yuk_gun"] < MIN_REJIM:
            return f"🟡 umut verici (yükselen piyasada az veri: {s['yuk_gun']}/{MIN_REJIM} gün)"
        if s["dus_gun"] < MIN_REJIM:
            return f"🟡 umut verici (düşen piyasada az veri: {s['dus_gun']}/{MIN_REJIM} gün)"
        if s["yuk_med"] <= 0:
            return "🟡 yalnızca düşen piyasada çalışıyor"
        if s["dus_med"] <= 0:
            return "🟡 yalnızca yükselen piyasada çalışıyor"
        return "✅ işe yarıyor"
    return "❌ şimdilik güvenme" if kotu else "➖ kararsız"


def stat_satiri(s, etiket=""):
    if not s:
        return ""
    m = f"   {etiket}{s['n']} sonuç · isabet %{s['isabet']:.0f} · ortanca {s['med']:+.1f}%"
    if s["fmed"] is not None:
        m += f"\n   piyasaya göre ortanca {s['fmed']:+.1f}% · piyasayı yenen %{s['yenen']:.0f}"
    return m


# ------------------------------------------------------------- simülasyon
def simulasyon(getiriler, islem=SIM_ISLEM, pay=SIM_PAY, komisyon=SIM_KOMISYON, n_sim=SIM_SENARYO, tohum=7):
    """Gerçek sinyal sonuçlarından rastgele seçerek (bootstrap) n_sim farklı işlem sırası dener.
    Her işlemde sermayenin %pay'ı kullanılır, komisyon her işlemden düşülür, kâr/zarar sermayeye eklenir."""
    r = np.asarray([g for g in getiriler if g is not None], dtype=float) / 100 - komisyon / 100
    if len(r) == 0:
        return None
    rng = np.random.default_rng(tohum)
    ornek = rng.choice(r, size=(n_sim, islem), replace=True)
    yol = np.cumprod(1 + pay / 100 * ornek, axis=1)
    tepe = np.maximum.accumulate(np.hstack([np.ones((n_sim, 1)), yol]), axis=1)[:, 1:]
    dusus = 100 * (yol / tepe - 1).min(axis=1)
    seri = np.zeros(n_sim, dtype=int)
    simdiki = np.zeros(n_sim, dtype=int)
    for j in range(islem):
        simdiki = np.where(ornek[:, j] < 0, simdiki + 1, 0)
        seri = np.maximum(seri, simdiki)
    son = 100 * (yol[:, -1] - 1)
    return {"n": len(r), "islem": islem, "pay": pay, "komisyon": komisyon, "senaryo": n_sim,
            "kar_olasilik": 100 * float((son > 0).mean()), "med": float(np.median(son)),
            "kotu": float(np.percentile(son, 5)), "iyi": float(np.percentile(son, 95)),
            "dusus_med": float(np.median(dusus)), "dusus_kotu": float(np.percentile(dusus, 5)),
            "seri_med": int(np.median(seri)), "seri_kotu": int(np.percentile(seri, 95)),
            "yol": 100 * (np.percentile(yol, [5, 50, 95], axis=0) - 1), "son": son}


def simulasyon_bolumu(kp):
    al = [k for k in kp if k["yon"] == "AL" and "g5" in k]
    g = [k["g5"] for k in al]
    if len(g) < SIM_MIN:
        return []
    s = simulasyon(g)
    e = [k["g5_endeks"] for k in al if "g5_endeks" in k]
    sk = simulasyon(e) if len(e) >= SIM_MIN else None
    m = [f"🎲 Simülasyon — kapanış AL ({s['n']} gerçek sonuçtan {s['senaryo']:,} senaryo)".replace(",", "."),
         f"   {s['islem']} işlem · işlem başına sermayenin %{s['pay']}'u · komisyon dahil",
         f"   kârla bitme olasılığı %{s['kar_olasilik']:.0f} · ortanca sonuç {s['med']:+.1f}%",
         f"   kötü senaryo (en kötü %5): {s['kotu']:+.1f}% · iyi senaryo: {s['iyi']:+.1f}%",
         *([f"   aynı günlerde BIST 100'e koysaydın ortanca: {sk['med']:+.1f}%"] if sk else []),
         f"   sermayede en büyük düşüş: genelde {s['dusus_med']:.1f}%, kötü senaryoda {s['dusus_kotu']:.1f}%",
         f"   arka arkaya kayıp: genelde {s['seri_med']}, kötü senaryoda {s['seri_kotu']} işlem"]
    if s["n"] < MIN_ORNEK:
        m.append(f"   ⚠️ {s['n']} sonuç az; simülasyon olduğundan iyi ya da kötü görünebilir")
    return m


def hazir_mi(s):
    """AL için gerçek parayla başlama şartları: (hazır mı, eksik şartlar)."""
    if not s:
        return False, ["henüz sonuç yok"]
    fmed, yenen = s["fmed"], s["yenen"]
    sartlar = [
        (s["n"] >= MIN_ORNEK, f"sonuç {s['n']}/{MIN_ORNEK}"),
        (s["isabet"] >= 55, f"isabet %{s['isabet']:.1f} (≥55)"),
        (s["med"] > 0, f"ortanca {s['med']:+.1f}% (>0)"),
        (fmed is not None and fmed > 0, "piyasaya göre ortanca " + (f"{fmed:+.1f}%" if fmed is not None else "yok") + " (>0)"),
        (s["fort"] is not None and s["fort"] > 0,
         "piyasaya göre ortalama " + (f"{s['fort']:+.1f}%" if s["fort"] is not None else "yok") + " (>0)"),
        (yenen is not None and yenen >= 55, "piyasayı yenen " + (f"%{yenen:.1f}" if yenen is not None else "yok") + " (≥55)"),
        (s["yuk_gun"] >= MIN_REJIM and (s["yuk_med"] or 0) > 0,
         f"yükselen piyasa: {s['yuk_gun']}/{MIN_REJIM} gün" + (f", ortanca {s['yuk_med']:+.1f}%" if s["yuk_med"] is not None else "")),
        (s["dus_gun"] >= MIN_REJIM and (s["dus_med"] or 0) > 0,
         f"düşen piyasa: {s['dus_gun']}/{MIN_REJIM} gün" + (f", ortanca {s['dus_med']:+.1f}%" if s["dus_med"] is not None else "")),
    ]
    eksik = [ad for tamam_mi, ad in sartlar if not tamam_mi]
    return not eksik, eksik


def deney_satiri():
    """Haftalık deneyin (deney.py) durumu, tek satır."""
    try:
        with open(os.path.join(KLASOR, "deney_durum.json"), encoding="utf-8") as f:
            dd = json.load(f)
    except Exception:
        return []
    iz, ok = dd.get("izlenen", []), dd.get("kullanilabilir", [])
    if ok:
        return [f"🧪 Deney: 🟢 {len(ok)} kural KULLANILABİLİR (ayrıntı Cumartesi deney mesajında)"]
    if iz:
        en = max((k.get("ileri") or {}).get("n", 0) for k in iz)
        return [f"🧪 Deney: {len(iz)} kural izlemede · ileri test en fazla {en}/30 işlem"]
    return ["🧪 Deney: izlemede kural yok (geçmişte tutarlı biçimde piyasayı yenen kural bulunamadı)"]


def hazirlik_bolumu(tamam, kp):
    adaylar = [("⏰ kapanış AL (5 gün)", istatistik([k for k in kp if k["yon"] == "AL"], "g5", "g5_fark", "g5_endeks"))]
    adaylar += [(f"{isim} AL", istatistik([k for k in tamam if k["strateji"] == isim and k["yon"] == "AL"]))
                for isim in ind.STRATEJILER]
    m = ["🚦 AL için hazır mı? (gerçek parayla küçük tutarla başlamak için)"]
    for ad, s in adaylar:
        hazir, eksik = hazir_mi(s)
        if hazir:
            m.append(f"✅ {ad}: HAZIR — küçük tutar, stop ve işlem başına en fazla %1-2 risk")
        else:
            m.append(f"❌ {ad}: hazır değil")
            m.append("   eksik: " + " · ".join(eksik[:3]) + (" …" if len(eksik) > 3 else ""))
    return m + deney_satiri()


def degerlendirme_yap(d, baslik):
    kayit = d["kayit"]
    hafta_bas = str(simdi().date() - timedelta(days=simdi().weekday()))
    tamam = [k for k in kayit if k.get("durum") == "tamam"]
    bu_hafta_yeni = [k for k in kayit if k["tarih"] >= hafta_bas]
    bu_hafta_biten = [k for k in tamam if k.get("sonuc_tarih", "") >= hafta_bas]
    iptal = sum(k.get("durum") == "iptal" for k in kayit)
    bekleyen = sum(not k.get("durum") for k in kayit)
    oran = 100 * iptal / (iptal + len(tamam)) if (iptal + len(tamam)) else 0

    m = [baslik, f"🕒 {simdi():%d.%m.%Y %H:%M}", "",
         f"Bu hafta {len(bu_hafta_yeni)} yeni sinyal, {len(bu_hafta_biten)} sinyalin sonucu belli oldu.",
         f"Sonuç bekleyen: {bekleyen}",
         f"Baştan beri: {len(tamam)} sonuç · gün içinde çıkıp kapanışta kaybolan {iptal} (%{oran:.0f})", "",
         *hazirlik_bolumu(tamam, d.get("kapanis", [])), "",
         f"📊 Strateji karnesi (sinyalden {SONUC_BAR} işlem günü sonra, kapanışta teyitli olanlar)"]
    for isim in ind.STRATEJILER:
        m.append(f"• {isim}")
        for yon in ("AL", "SAT"):
            grup = [k for k in tamam if k["strateji"] == isim and k["yon"] == yon]
            s = istatistik(grup)
            m.append(f"   {yon}: {karar(s)}")
            if s:
                m.append(stat_satiri(s, "   ").replace("\n   ", "\n      "))
            if s and s["n"] >= MIN_ORNEK:  # yeterli veri varsa yükselen/düşen dönem ayrımı
                for etiket, alt in (("BIST yükselirken", [k for k in grup if k.get("endeks", 0) > 0]),
                                    ("BIST düşerken", [k for k in grup if k.get("endeks", 0) < 0])):
                    if alt:
                        gun = len({k["tarih"] for k in alt})
                        m.append(stat_satiri(istatistik(alt), f"   {etiket} ({gun} sinyal günü): ")
                                 .replace("\n   ", "\n      "))
    zayif = istatistik([k for k in tamam if k["yon"] == "AL" and k.get("piyasa") == "zayif"])
    guclu = istatistik([k for k in tamam if k["yon"] == "AL" and k.get("piyasa") == "guclu"])
    belirsiz = istatistik([k for k in tamam if k["yon"] == "AL" and not k.get("piyasa")])
    if zayif or guclu or belirsiz:
        m += ["", "🧭 AL sinyalleri piyasa durumuna göre"]
        if guclu:
            m.append(stat_satiri(guclu, "piyasa güçlüyken: "))
        if zayif:
            m.append(stat_satiri(zayif, "piyasa zayıfken: "))
        if belirsiz:
            m.append(stat_satiri(belirsiz, "piyasa durumu bilinmeyen: "))
    endeksli = [k["endeks"] for k in tamam if "endeks" in k]
    if endeksli:
        m.append(f"• BIST 100 aynı dönemlerde ortanca {st.median(endeksli):+.1f}% "
                 f"({sum(v > 0 for v in endeksli)} yükselen, {sum(v < 0 for v in endeksli)} düşen dönem)")

    # Kapanış adayları
    kp = d["kapanis"]
    if kp:
        m += ["", "⏰ Kapanış adayları (kapanışta girilseydi)"]
        for yon in ("AL", "SAT"):
            g = [k for k in kp if k["yon"] == yon]
            s1, s5 = istatistik(g, "g1", "_yok", "_yok"), istatistik(g, "g5", "g5_fark", "g5_endeks")
            if not s1 and not s5:
                m.append(f"• {yon}: {len(g)} aday, sonuç bekleniyor")
                continue
            m.append(f"• {yon}: {karar(s5)}")
            if s1:
                m.append(f"   ertesi gün: {s1['n']} sonuç · isabet %{s1['isabet']:.0f} · ortanca {s1['med']:+.1f}%")
            if s5:
                m.append(stat_satiri(s5, "5 gün: "))

    sim = simulasyon_bolumu(kp or [])
    if sim:
        m += [""] + sim

    enler = []
    if bu_hafta_biten:
        s = sorted(bu_hafta_biten, key=lambda k: k["yonlu"], reverse=True)
        enler += ["", "🏆 Bu haftanın en iyileri"]
        enler += [f"  {k['kod']} {k['yon']} ({k['strateji']}) {k['yonlu']:+.1f}%" for k in s[:3]]
        if len(s) > 3:
            enler += ["", "⚠️ En kötüleri"]
            enler += [f"  {k['kod']} {k['yon']} ({k['strateji']}) {k['yonlu']:+.1f}%" for k in s[-3:][::-1]]

    son = ["", f"Karar için en az {MIN_ORNEK} sonuç ve hem yükselen hem düşen piyasadan en az {MIN_REJIM}'er farklı sinyal günü gerekir.",
          "✅ için ortanca iki piyasada da pozitif olmalı.",
          "Ortanca: tipik sinyalin sonucu (uç örneklerden etkilenmez). Piyasaya göre: sinyal getirisi eksi aynı dönemde BIST 100.",
          "Eğitim amaçlıdır, yatırım tavsiyesi değildir."]
    metin = "\n".join(m + enler + son)
    if len(metin) > 4000:  # Telegram sınırı: önce en iyi/kötüleri çıkar
        metin = "\n".join(m + son)
    return metin[:4000]


# ------------------------------------------------------------- mesaj
def basarisizlar(kayit):
    """Karnede '❌ şimdilik güvenme' alan (strateji, yön) çiftleri."""
    tamam = [k for k in kayit if k.get("durum") == "tamam"]
    return {(isim, yon) for isim in ind.STRATEJILER for yon in ("AL", "SAT")
            if karar(istatistik([k for k in tamam if k["strateji"] == isim and k["yon"] == yon])).startswith("❌")}


def mesaj_yap(sinyaller, baslik, piyasa=None, kotu=frozenset()):
    al = sorted((s for s in sinyaller if s["yon"] == "AL"), key=lambda s: s["kod"])
    sat = sorted((s for s in sinyaller if s["yon"] == "SAT"), key=lambda s: s["kod"])
    m = f"{baslik}\n🕒 {simdi():%d.%m.%Y %H:%M}\n"
    satir = lambda s: (f"{s['kod']:7s} {s['fiyat']:>9.2f}  ({s['strateji']})"
                       + (" ❌" if (s["strateji"], s["yon"]) in kotu else ""))
    if al:
        m += "\n🟢 AL\n"
        if piyasa == "zayif":
            m += "⚠️ Piyasa zayıf (BIST 100, 50 günlük ortalamanın altında). AL sinyallerinde dikkat.\n"
        m += "\n".join(satir(s) for s in al)
    if sat:
        m += "\n\n🔴 SAT\n" + "\n".join(satir(s) for s in sat)
    if any((s["strateji"], s["yon"]) in kotu for s in sinyaller):
        m += "\n\n❌ Bu strateji ve yön karnede başarısız (şimdilik güvenme)."
    return m[:4000]


def seans_icinde():
    s = simdi()
    return s.weekday() < 5 and (10, 0) <= (s.hour, s.minute) < (18, 0)


# ------------------------------------------------------------- çalışma biçimleri
def kapanis_calis(d, token, chat_id, test):
    bugun = str(simdi().date())
    if not test:
        if simdi().weekday() >= 5 or d["son_kapanis"] == bugun:
            print("Kapanış: bugün gerekmiyor.")
            return
        hedef = simdi().replace(hour=KAPANIS_HEDEF[0], minute=KAPANIS_HEDEF[1], second=0, microsecond=0)
        bekle = (hedef - simdi()).total_seconds()
        if bekle > 0:
            print(f"Kapanış: {bekle / 60:.0f} dk bekleniyor...")
            time.sleep(bekle)
        if (simdi().hour, simdi().minute) > KAPANIS_SON:
            print("Kapanış: geç kalındı, mesaj gönderilmedi.")
            return
    endeks = endeks_yukle()
    piyasa = piyasa_durumu(endeks)
    _, hesap, alinan = tara(ind.bist_listesi())
    al, sat = kapanis_adaylari(hesap, sadece_bugun=not test)
    baslik = "⏰ Kapanış öncesi adaylar" + (" (test)" if test else "")
    gitti = gonder(kapanis_mesaji(al, sat, piyasa, baslik, basarisizlar(d["kayit"])), token, chat_id)
    portfoy = portfoy_oku()
    elde = [x for x in sat if x["kod"] in portfoy]
    if elde:
        gonder("🚨 ELİNDEKİ HİSSE kapanış SAT adayları arasında:\n" +
               "\n".join(f"🔴 {x['kod']} ({portfoy[x['kod']]['adet']:g} adet) · {x['fiyat']:.2f} · puan {x['puan']}"
                         for x in elde) +
               "\n\nKapanış SAT adayları 5 günde piyasanın gerisinde kalma eğiliminde (karne: piyasayı yenen %68)."
               "\nEğitim amaçlıdır, yatırım tavsiyesi değildir.", token, chat_id)
    if gitti and not test:
        saat = f"{simdi():%H:%M}"
        for x in al + sat:
            d["kapanis"].append({"kod": x["kod"], "yon": x["yon"], "tarih": bugun, "fiyat_1747": x["fiyat"],
                                 "puan": x["puan"], "skor": x["skor"], "piyasa": piyasa, "saat": saat})
        d["son_kapanis"] = bugun
    print(f"Kapanış: {alinan} hisse, {len(al)} AL ve {len(sat)} SAT adayı.")


# ------------------------------------------------------------- portföy (gizli)
# Portföy GitHub Secret "PORTFOY" içinde durur, repoya ve loglara YAZILMAZ (repo herkese açık).
# Biçim: her satıra (ya da ; ile ayrılmış) "KOD ADET [MALİYET]", örn: "THYAO 100 285,50; ASELS 40"
def _sayi(x):
    """'285,50' / '1.250,75' / '285.50' -> float"""
    if "," in x:
        x = x.replace(".", "").replace(",", ".")
    return float(x)


def portfoy_oku(metin=None):
    metin = os.environ.get("PORTFOY", "") if metin is None else metin
    sonuc = {}
    for parca in metin.replace("\n", ";").split(";"):
        alan = parca.replace("\t", " ").split()
        if len(alan) < 2:
            continue
        try:
            kod = alan[0].upper().replace(".IS", "")
            adet = float(alan[1].replace(".", "").replace(",", ""))  # BIST'te adet tam sayı
            maliyet = _sayi(alan[2]) if len(alan) > 2 else None
            if adet > 0:
                sonuc[kod] = {"adet": adet, "maliyet": maliyet}
        except ValueError:
            continue
    return sonuc


def portfoy_hesap(portfoy, hesap):
    """Portföydeki ama BIST 100 taramasında olmayan hisseleri ayrıca indirip hesaplar."""
    eksik = [k for k in portfoy if k not in hesap]
    if eksik:
        try:
            _, ek, _ = tara(eksik)
            hesap = {**hesap, **ek}
        except Exception:
            pass
    return hesap


def portfoy_uyarisi(yeni, portfoy, piyasa):
    """Elindeki hisselerde yeni SAT sinyali çıktıysa ayrı, öne çıkan bir uyarı."""
    sat = [s for s in yeni if s["yon"] == "SAT" and s["kod"] in portfoy]
    if not sat:
        return None
    m = ["🚨 ELİNDEKİ HİSSEDE SAT SİNYALİ", f"🕒 {simdi():%d.%m.%Y %H:%M}", ""]
    for s in sat:
        m.append(f"🔴 {s['kod']} ({portfoy[s['kod']]['adet']:g} adet) · {s['fiyat']:.2f} · {s['strateji']}")
    m.append("")
    if piyasa == "zayif":
        m.append("Piyasa zayıf (BIST 100 50 günlük ortalamanın altında): karnede SAT sinyalleri böyle dönemlerde "
                 "en güçlü halinde. Çıkış ya da stop sıkılaştırmayı değerlendir.")
    else:
        m.append("Piyasa güçlü: SAT sinyali bu dönemlerde daha zayıf (hisse çoğu zaman yine yükseliyor ama piyasanın "
                 "gerisinde kalıyor). Stop seviyeni kontrol et.")
    if seans_icinde():
        m.append("Gün içi ön sinyal; kapanışta değişebilir.")
    m.append("Eğitim amaçlıdır, yatırım tavsiyesi değildir.")
    return "\n".join(m)


def portfoy_ozeti(portfoy, hesap, piyasa, bugun_sat=frozenset()):
    m = ["💼 Portföy özeti (kapanış)", f"🕒 {simdi():%d.%m.%Y %H:%M}",
         f"Piyasa: {'güçlü 🟢' if piyasa == 'guclu' else 'zayıf ⚠️' if piyasa == 'zayif' else 'bilinmiyor'}", ""]
    toplam = onceki_toplam = maliyet_toplam = maliyetli_deger = 0.0
    dikkat = []
    for kod, p in sorted(portfoy.items()):
        if kod not in hesap:
            m.append(f"• {kod}: veri alınamadı")
            continue
        df, diziler = hesap[kod]
        r = df.iloc[-1]
        c, c0 = float(r["Close"]), float(df["Close"].iloc[-2])
        deger = c * p["adet"]
        toplam += deger
        onceki_toplam += c0 * p["adet"]
        puan = int(r["Karma_puan"]) if "Karma_puan" in df else 0
        stop = c - 2 * float(r["ATR"])
        satir = f"• {kod} {p['adet']:g} adet · {c:.2f} ({100 * (c / c0 - 1):+.1f}%) · {deger:,.0f} TL".replace(",", ".")
        if p["maliyet"]:
            kz = (c - p["maliyet"]) * p["adet"]
            maliyet_toplam += p["maliyet"] * p["adet"]
            maliyetli_deger += deger
            satir += f"\n   maliyete göre {100 * (c / p['maliyet'] - 1):+.1f}% ({kz:+,.0f} TL)".replace(",", ".")
        durum = []
        durum.append(f"karma puan {puan:+d}")
        durum.append("trend üstü" if c > float(r["EMA_uzun"]) else "50 günlük ortalamanın ALTINDA")
        durum.append(f"2 ATR stop ≈ {stop:.2f}")
        satir += "\n   " + " · ".join(durum)
        uyari = kod in bugun_sat or any(d[-1] == -1 for d in diziler.values())
        if uyari:
            satir += "\n   🔴 bugün SAT sinyali var"
            dikkat.append(kod)
        elif puan <= -3:
            dikkat.append(kod)
        m.append(satir)
    if toplam:
        m += ["", f"Toplam değer: {toplam:,.0f} TL · bugün {toplam - onceki_toplam:+,.0f} TL "
                  f"({100 * (toplam / onceki_toplam - 1):+.1f}%)".replace(",", ".")]
        if maliyet_toplam:
            m.append(f"Maliyeti girilenlerde toplam: {maliyetli_deger - maliyet_toplam:+,.0f} TL "
                     f"({100 * (maliyetli_deger / maliyet_toplam - 1):+.1f}%)".replace(",", "."))
    if dikkat:
        m += ["", "⚠️ Dikkat: " + ", ".join(dikkat) + " (SAT sinyali ya da karma puan çok düşük)"]
    m += ["", "Fiyatlar ~15 dk gecikmeli kapanış verisidir; işlemden önce eTrader'da kontrol et.",
          "Hisse alıp sattıysan GitHub'daki PORTFOY ayarını güncelle.",
          "Eğitim amaçlıdır, yatırım tavsiyesi değildir."]
    return "\n".join(m)[:4000]


def normal_calis(d, token, chat_id, test):
    endeks = endeks_yukle()
    piyasa = piyasa_durumu(endeks)
    kodlar = ind.bist_listesi()
    sinyaller, hesap, alinan = tara(kodlar)
    print(f"{alinan}/{len(kodlar)} hisse verisi alındı, son barda {len(sinyaller)} sinyal var. Piyasa: {piyasa}")

    gorulen_set = {tuple(x) for x in d["gorulen"]}
    yeni = [s for s in sinyaller if (s["kod"], s["strateji"], s["yon"], s["tarih"]) not in gorulen_set]
    print(f"Yeni sinyal: {len(yeni)}")

    if yeni:
        ek = " · gün içi ön sinyal, kapanışta değişebilir" if seans_icinde() else ""
        if not gonder(mesaj_yap(yeni, f"📊 {len(yeni)} yeni sinyal{ek}", piyasa,
                              basarisizlar(d["kayit"])), token, chat_id):
            print("Yeni sinyaller gönderilemedi; bir sonraki çalışmada tekrar denenecek.")
            yeni = []
    elif test:
        ozet = mesaj_yap(sinyaller, "✅ Bulut tarama çalışıyor. Yeni sinyal yok.\nBugünkü sinyaller:", piyasa,
                         basarisizlar(d["kayit"])) \
            if sinyaller else "✅ Bulut tarama çalışıyor. Şu an sinyal yok."
        gonder(ozet + f"\n\n{alinan}/{len(kodlar)} hisse tarandı.", token, chat_id)

    portfoy = portfoy_oku()
    if portfoy:
        try:
            msj = portfoy_uyarisi(yeni, portfoy, piyasa)
            if msj:
                gonder(msj, token, chat_id)
        except Exception:
            print("Portföy uyarısı hazırlanamadı.")  # ayrıntı yazma: loglar herkese açık

    d["gorulen"] += [[s["kod"], s["strateji"], s["yon"], s["tarih"]] for s in yeni]
    kayitli = {(k["kod"], k["strateji"], k["yon"], k["tarih"]) for k in d["kayit"]}
    for s in yeni:
        if (s["kod"], s["strateji"], s["yon"], s["tarih"]) not in kayitli:
            d["kayit"].append({**s, "saat": f"{simdi():%H:%M}", "piyasa": piyasa})

    # Kapanış teyidi: hafta içi 18:15'ten sonra, günde bir kez
    s = simdi()
    bugun = str(s.date())
    if s.weekday() < 5 and (s.hour, s.minute) >= TEYIT_SAAT and d["son_teyit"] != bugun:
        msj = teyit_mesaji(d["kayit"], hesap, piyasa)
        if not msj or gonder(msj, token, chat_id):
            d["son_teyit"] = bugun
            if portfoy:
                try:
                    bugun_sat = {k["kod"] for k in d["kayit"] if k["tarih"] == bugun and k["yon"] == "SAT"
                                 and k.get("teyit")}
                    gonder(portfoy_ozeti(portfoy, portfoy_hesap(portfoy, hesap), piyasa, bugun_sat), token, chat_id)
                except Exception:
                    print("Portföy özeti hazırlanamadı.")
        else:
            for k in d["kayit"]:  # bir sonraki çalışmada yeniden değerlendirilsin
                if k["tarih"] == bugun:
                    k.pop("teyit", None)

    biten = sonuclari_doldur(d["kayit"], hesap)
    piyasa_doldur(d["kayit"], endeks)
    endeks_ekle(d["kayit"], endeks)
    kapanis_sonuclari(d["kapanis"], hesap)
    endeks_ekle(d["kapanis"], endeks, getiri="g5", t1="g5_tarih", onek="g5_")
    print(f"Sonuçlanan kayıt: {len(biten)} · toplam kayıt: {len(d['kayit'])} · kapanış kaydı: {len(d['kapanis'])}")

    hafta = f"{s.isocalendar()[0]}-H{s.isocalendar()[1]}"
    if s.weekday() == 4 and s.hour >= 17 and d["son_ozet"] != hafta:
        if gonder(degerlendirme_yap(d, f"📈 Haftalık değerlendirme ({hafta})"), token, chat_id):
            d["son_ozet"] = hafta
    elif test:
        gonder(degerlendirme_yap(d, "📈 Değerlendirme (test)"), token, chat_id)


# ------------------------------------------------------------- gün boyu döngü
SEANS_BAS = (10, 1)   # ilk tarama
TARAMA_DK = 15        # taramalar arası dakika


def _git(*a):
    return subprocess.run(["git", *a], cwd=KLASOR, capture_output=True, text=True)


def git_aktif():
    return os.environ.get("GITHUB_ACTIONS") == "true"


def git_senkron():
    """Depodaki en güncel kaydı alır. Yereldeki her şey depodakiyle değiştirilir;
    böylece eski bir kopyayla çalışmak ve birleştirme çakışması imkânsız olur."""
    if not git_aktif():
        return
    for _ in range(3):
        if _git("fetch", "-q", "origin", "main").returncode == 0:
            _git("reset", "-q", "--hard", "origin/main")
            return
        time.sleep(5)
    print("Uyarı: depodan güncel kayıt alınamadı.")


def git_kaydet():
    """gorulen.json'u depoya yazar. Gönderilemezse kayıt bir sonraki turda
    depodaki sürümden yeniden kurulur (en kötü ihtimalle bir tur tekrar edilir)."""
    if not git_aktif():
        return
    _git("add", "gorulen.json")
    if _git("diff", "--cached", "--quiet").returncode == 0:
        return
    _git("-c", "user.name=tarama-bot", "-c", "user.email=tarama-bot@users.noreply.github.com",
         "commit", "-q", "-m", "Tarama durumu güncellendi")
    for _ in range(3):
        if _git("push", "-q", "origin", "HEAD:main").returncode == 0:
            return
        time.sleep(5)
    print("Uyarı: kayıt depoya yazılamadı.")


def sonraki_calismayi_baslat():
    """Bu iş GitHub'ın 6 saatlik sınırına yaklaşınca devamı için yeni bir çalışma başlatır."""
    depo, tok = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    if not depo or not tok:
        print("Devam çalışması başlatılamadı: GitHub bilgisi yok.")
        return False
    import urllib.request
    istek = urllib.request.Request(
        f"https://api.github.com/repos/{depo}/actions/workflows/tarama.yml/dispatches",
        data=json.dumps({"ref": "main", "inputs": {"mod": "dongu", "test": "false"}}).encode(),
        headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"}, method="POST")
    try:
        urllib.request.urlopen(istek, timeout=20)
        print("Devam çalışması başlatıldı.")
        return True
    except Exception as e:
        print("Devam çalışması başlatılamadı:", e)
        return False


def sonraki_zaman(an):
    """Bir sonraki çalışma anı: 15 dakikalık dilimler (xx:01, :16, :31, :46) ya da 17:47 kapanış."""
    bas = an.replace(hour=SEANS_BAS[0], minute=SEANS_BAS[1], second=0, microsecond=0)
    if an < bas:
        return bas
    gecen = int((an - bas).total_seconds() // 60) // TARAMA_DK + 1
    aday = bas + timedelta(minutes=gecen * TARAMA_DK)
    kapanis = an.replace(hour=KAPANIS_HEDEF[0], minute=KAPANIS_HEDEF[1], second=0, microsecond=0)
    if an < kapanis < aday:
        return kapanis
    return aday


PENCERE_BAS = (9, 0)    # bundan önce başlayan çalışma beklemez, hemen kapanır
IS_SURESI_DK = 330      # GitHub 6 saat sınırına takılmadan devri başlat


def dongu_calis(token, chat_id, bitis):
    """Bitiş saatine kadar düzenli tarar; 17:47'de kapanış adaylarını, 18:15'ten sonra teyidi gönderir.
    Gece/hafta sonu başlatılırsa beklemeden çıkar; uzun sürerse devamını yeni bir çalışmaya devreder."""
    basla = simdi()
    if basla.weekday() >= 5 or not (PENCERE_BAS <= (basla.hour, basla.minute) < bitis):
        print(f"Döngü: {basla:%a %H:%M} çalışma saatleri dışında, beklemeden çıkılıyor.")
        return
    son_an = basla + timedelta(minutes=IS_SURESI_DK)
    print(f"Döngü başladı: {basla:%H:%M}, bitiş {bitis[0]:02d}:{bitis[1]:02d}, devir en geç {son_an:%H:%M}")
    while True:
        an = simdi()
        if an.weekday() >= 5 or (an.hour, an.minute) >= bitis:
            break
        hedef = sonraki_zaman(an)
        if (hedef.hour, hedef.minute) >= bitis:
            break
        if hedef > son_an:
            sonraki_calismayi_baslat()
            break
        bekle = (hedef - simdi()).total_seconds()
        if bekle > 0:
            time.sleep(bekle)
        git_senkron()
        an = simdi()
        try:
            d = durum_yukle()
        except Exception as e:
            print(f"Tur atlandı ({an:%H:%M}): kayıt dosyası okunamadı: {e}")
            continue
        try:
            if KAPANIS_HEDEF <= (an.hour, an.minute) <= KAPANIS_SON and d["son_kapanis"] != str(an.date()):
                kapanis_calis(d, token, chat_id, test=False)
            else:
                normal_calis(d, token, chat_id, test=False)
        except Exception as e:  # tek bir turdaki hata tüm günü durdurmasın
            print(f"Tur hatası ({an:%H:%M}): {e}")
        durum_kaydet(d)
        git_kaydet()
    print(f"Döngü bitti: {simdi():%H:%M}")


def main():
    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    test = os.environ.get("TEST_MODU", "").lower() == "true"
    mod = os.environ.get("MOD", "normal").strip() or "normal"
    if not token or not chat_id:
        sys.exit("TELEGRAM_TOKEN ve TELEGRAM_CHAT_ID secret'ları eksik.")
    if mod == "dongu":
        bitis = tuple(int(x) for x in os.environ.get("BITIS", "18:40").split(":"))
        dongu_calis(token, chat_id, bitis)
        return
    git_senkron()
    d = durum_yukle()
    if mod == "kapanis":
        kapanis_calis(d, token, chat_id, test)
    else:
        normal_calis(d, token, chat_id, test)
    durum_kaydet(d)
    git_kaydet()


if __name__ == "__main__":
    main()
