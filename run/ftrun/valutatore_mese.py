"""Il Valutatore applicato a un "mese vero" (cartella con mese.json, mese.csv, notti.csv, stati/).

Cinque controlli, tutti in codice fisso (stesso Archivio, stesso verdetto):
  1. la flotta non collassa: esagoni occupati e distanza media dal centro a fine mese contro quelli della
     fine della PRIMA SETTIMANA della stessa traiettoria (dal 14/12 sera; prima era il giorno 0, che resta
     nella misura), su due livelli: sotto le soglie di blocco è fallito, fra blocco e fedeltà è un'attenzione;
  2. la batteria non deriva: quanti VEICOLI finiscono il mese sotto la soglia di noleggio, per traiettoria
     (dal 14/12 sera; prima erano i passi con batteria bassa, che restano nella misura);
  3. confronto sul mese intero (non per giorno): corse servite al giorno, gemello contro oggi, con la
     fascia di incertezza delle giornate singole;
  4. vicino alla realtà: il piano di oggi deve restare vicino alla quota servita reale per TUTTO il mese
     (prima e ultima settimana), se il riferimento esiste per quel mese e turno;
  5. il conto in euro: ricavo delle corse meno il lavoro del mese meno il rischio di rimozione degli
     esagoni dove i veicoli passano la notte (riferimenti/economia.yaml e rimozioni_per_esagono.csv).
Il verdetto è sul confronto "gemello contro oggi": ok / incerto / non credibile, con il motivo.
  non credibile: almeno un controllo fallito, cioè qualcosa che nella realtà non può succedere;
  incerto:       nessun fallito, ma la differenza sul mese è dentro il rumore delle giornate;
  ok:            negli altri casi.
Un'attenzione non cambia il verdetto: finisce nei "Limiti dichiarati" di verdetto.md e verdetto.json.
Accanto al verdetto escono gli indici del mese (`ftrun/indici.py`): si leggono, non entrano nel verdetto.
Fa eccezione il conto in euro, che si marca `blocca_verdetto`: li' l'attenzione non e' un limite noto del
mondo simulato ma il risultato che si rovescia, quindi porta il verdetto a "incerto".

Uso:  python -m ftrun.valutatore_mese ~/FleetTwin_dati/archivio/<mese> [--riferimenti riferimenti/milano.yaml]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import yaml

from . import dove_perde, indici
from .valutatore import ATTENZIONE, FALLITO, NON_VERIFICABILE, OK, RIFERIMENTI_PREDEFINITI, _in_intervallo

FORMATO = 6      # 2 (13/12): due livelli per "la flotta non collassa", limiti dichiarati, verdetto che boccia
                 # solo il fallito; piu' (10/12) il quinto controllo, il conto in euro, che puo' bloccare.
                 # 3 (14/12): il conto dichiara la sua unita' (`misura.unita`) e le chiavi non la dicono
                 # piu' nel nome (`margine`, non `margine_eur`), perche' su Leonardo il conto e' in token
                 # 4 (14/12): la chiave `indici` e la sezione "Indici" (`ftrun/indici.py`). Si aggiunge e
                 # basta: i cinque controlli e il verdetto sono quelli del formato 3
                 # 5 (14/12 sera): "la flotta non collassa" confronta la fine del mese con la fine della
                 # prima settimana, non col giorno 0; "la batteria non deriva" conta i veicoli sotto la
                 # soglia di noleggio a fine mese, non i passi. Lo stesso mese puo' cambiare esito
                 # 6 (17/12): la chiave `dove_perde` e la sezione "Dove il gemello perde richieste"
                 # (`ftrun/dove_perde.py`). Si aggiunge e basta, come gli indici: controlli e verdetto
                 # sono quelli del formato 5
DIFFERENZA = "differenza sul mese"


def _stato(cartella: Path, nome: str) -> dict:
    z = np.load(cartella / "stati" / nome, allow_pickle=False)
    return {k: z[k] for k in ("cell", "soc", "fault", "busy")}


def _coordinate(cartella: Path) -> np.ndarray | None:
    """Latitudine e longitudine degli esagoni, dagli indici H3 salvati nel file di stato (formato F)."""
    try:
        import h3
    except ImportError:
        return None
    z = np.load(cartella / "stati" / "giorno_00_inizio.npz", allow_pickle=False)
    if "cells" not in z.files:
        return None
    return np.array([h3.cell_to_latlng(str(c)) for c in z["cells"]])


def _distanza_km(latlng: np.ndarray, centro: tuple) -> np.ndarray:
    return np.hypot((latlng[:, 0] - centro[0]) * 111.0, (latlng[:, 1] - centro[1]) * 78.0)


def _descrivi_flotta(stato: dict, dist: np.ndarray | None) -> dict:
    n = np.bincount(stato["cell"], minlength=len(dist) if dist is not None else 0)
    d = {"esagoni_occupati": int((n > 0).sum()),
         "nei_10_piu_pieni": int(np.sort(n)[::-1][:10].sum()), "veicoli": int(len(stato["cell"]))}
    if dist is not None:
        d["km_dal_centro_medi"] = round(float(dist[stato["cell"]].mean()), 2)
    return d


def _livello_flotta(q: float, k: float | None, fedelta: tuple, blocco: tuple) -> str:
    """Esito per una traiettoria, da `q` (esagoni occupati, fine su inizio) e `k` (km dal centro, fine su inizio;
    None senza coordinate). Le soglie sono coppie (esagoni, km): sotto il blocco FALLITO, sotto la fedeltà ATTENZIONE."""
    def sotto(soglie: tuple) -> bool:
        return q < soglie[0] or (k is not None and k < soglie[1])
    return FALLITO if sotto(blocco) else (ATTENZIONE if sotto(fedelta) else OK)


def _economia(riferimenti: Path) -> tuple[dict, dict, str] | tuple[None, None, None]:
    """I parametri economici e il rischio di rimozione per veicolo-giorno fermo in ogni esagono.

    DUE FILE POSSIBILI, stessa forma del conto. Quello di casa e' in EURO, e' il vero e non lascia il
    portatile. Quello che sale su Leonardo e' in TOKEN, l'unita' di lavoro del contratto, e lo scrive
    `python -m ftrun.offusca`: il conto e' lineare in ogni importo, quindi dividere tutto per il prezzo
    di un token non cambia ne' il segno del confronto ne' il rapporto col tetto. L'unita' e' dichiarata
    nel file (`unita`), MAI dedotta: e' lo stesso errore delle unita' del consumo e di `lam`.
    Tornano (parametri, tariffa per esagono, unita') oppure (None, None, None)."""
    base = Path(riferimenti).expanduser().parent
    f_eco, f_rim = base / "economia.yaml", base / "rimozioni_per_esagono.csv"
    if not (f_eco.exists() and f_rim.exists()):
        return None, None, None
    eco = yaml.safe_load(f_eco.read_text())
    unita = str(eco.get("unita", "euro"))

    def num(*strade, difetto=None):
        for s in strade:
            d, k = eco, None
            for k in s.split("."):
                if not isinstance(d, dict) or k not in d:
                    d = None
                    break
                d = d[k]
            if d is not None:
                return d
        if difetto is None:
            raise KeyError(f"economia.yaml: manca {strade[0]}")
        return difetto

    par = {"ricavo_per_corsa": float(num("ricavo_per_corsa", "ricavi.giugno_2026.RICAVO_NETTO_PER_CORSA_EUR")),
           "lavoro_mese": float(num("lavoro_mese", "costi.operatore_mese_eur")),
           "tetto": float(num("tetto_massimo_mese", "costi.TETTO_MASSIMO_MESE_EUR")),
           "scarto": float(num("scarto_di_sicurezza", "costi.SCARTO_DI_SICUREZZA_EUR", difetto=0)),
           "costo_token": float(num("costo_token", "costi.COSTO_TOKEN_EUR")),
           "token_per_intervento": float(num("token_per_intervento",
                                             "token_come_unita_di_lavoro.token_per_intervento")),
           "token_per_turno": float(num("token_per_turno", "token_come_unita_di_lavoro.token_per_turno")),
           "soglia": num("soglia_token_compresi", "costi.soglia_token_compresi", difetto="capacita_turni")}
    tariffe = {}
    with f_rim.open() as fh:
        for r in csv.DictReader(fh):
            tariffe[r["h3"]] = float(r.get("eur_attesi_per_veicolo_giorno", r.get("attesi_per_veicolo_giorno")))
    return par, tariffe, unita


def _rimozioni_attese(cartella: Path, giorni: int, traiettoria: str, euro: dict) -> float:
    """Euro attesi di rimozione nel mese: per ogni notte, ogni veicolo paga il rischio del suo esagono."""
    z = np.load(cartella / "stati" / "giorno_00_inizio.npz", allow_pickle=False)
    if "cells" not in z.files:
        return float("nan")
    media = sum(euro.values()) / len(euro) if euro else 0.0
    tariffa = np.array([euro.get(str(c), media) for c in z["cells"]])
    tot = 0.0
    for n in range(1, giorni + 1):
        f = cartella / "stati" / f"giorno_{n:02d}_{traiettoria}.npz"
        if not f.exists():
            return float("nan")
        tot += float(tariffa[np.load(f, allow_pickle=False)["cell"]].sum())
    return tot


def _leggi_mese(cartella: Path) -> tuple:
    info = json.loads((cartella / "mese.json").read_text())
    righe = list(csv.DictReader(open(cartella / "mese.csv")))
    scheda = yaml.safe_load((cartella / "scheda.yaml").read_text())
    per = {t: [r for r in righe if r["traiettoria"] == t] for t in ("gemello", "oggi")}
    return info, per, scheda


def controlli_mese(cartella: Path, info: dict, per: dict, scheda: dict, rif: dict,
                   riferimenti: Path = RIFERIMENTI_PREDEFINITI) -> list:
    rm = rif.get("mese", {})
    giorni = info["giorni"]
    sett = min(7, giorni)
    out = []
    dist = None
    ll = _coordinate(cartella)
    if ll is not None:
        dist = _distanza_km(ll, tuple(rm.get("centro_latlng", (45.4642, 9.19))))

    # 1 · La flotta non collassa (per ogni traiettoria), su due livelli.
    # Soglie di FEDELTÀ (0,85 e 0,90): misurate sulla telemetria, dicono quanto la flotta vera tiene la sua forma.
    # Soglie di BLOCCO (0,60 e 0,70): sotto, la flotta si è ritirata come nella realtà non può succedere.
    # Fra le due il mondo simulato si stringe più del vero: è un limite da dichiarare, non un motivo per bocciare.
    # DAL 14/12 SERA la fine del mese si confronta con la fine della PRIMA SETTIMANA della stessa traiettoria, non
    # col giorno 0. Il giorno 0 è una disposizione di partenza che nessuna traiettoria ha ancora vissuto: nei primi
    # giorni la flotta si assesta (sui mesi della demo gli esagoni occupati calano nella prima settimana, per il gemello come
    # per il piano di oggi), e contro il giorno 0 il controllo misurava quel rodaggio, uguale in ogni mese. Anche le
    # soglie di fedeltà sono misurate così sulla telemetria: ultima settimana su prima (`dispersione_reale`).
    # COSA RESTA (i 20 mesi della demo, rivalutati il 14/12 sera): dopo la prima settimana gli esagoni tengono (una
    # traiettoria su 40 sotto 0,85), ma la distanza dal centro scende ancora (nella realtà
    # sale). L'attenzione resta su una parte dei mesi, e in tutti è per la distanza dal centro:
    # il rodaggio spiegava gli esagoni, non il ritiro verso il centro, che continua.
    # Il confronto dal giorno 0 resta nella misura (`fine_su_inizio`, `livello_dal_giorno_0`). Se lo stato di fine
    # prima settimana non c'è (un Archivio vecchio, o un mese di una settimana sola) vale ancora il giorno 0, e la
    # misura lo dice (`riferimento`).
    inizio = _descrivi_flotta(_stato(cartella, "giorno_00_inizio.npz"), dist)
    fine = {t: _descrivi_flotta(_stato(cartella, f"giorno_{giorni:02d}_{t}.npz"), dist) for t in per}
    prima_sett = {t: (_descrivi_flotta(_stato(cartella, f"giorno_{sett:02d}_{t}.npz"), dist)
                      if sett < giorni and (cartella / "stati" / f"giorno_{sett:02d}_{t}.npz").exists() else None)
                  for t in per}
    fedelta = (rm.get("esagoni_occupati_quota_minima", 0.85), rm.get("km_dal_centro_quota_minima", 0.90))
    blocco = (rm.get("esagoni_occupati_quota_blocco", 0.60), rm.get("km_dal_centro_quota_blocco", 0.70))

    def rapporto(f: dict, da: dict) -> tuple:
        q = f["esagoni_occupati"] / max(1, da["esagoni_occupati"])
        k = (f["km_dal_centro_medi"] / da["km_dal_centro_medi"]) if dist is not None else None
        return q, k, {"esagoni_occupati": round(q, 3), "km_dal_centro": None if k is None else round(k, 3)}

    rapporti0, livelli0, rapporti, livelli, riferimento, strette, vicine = {}, {}, {}, {}, {}, {}, []
    for t, f in fine.items():
        q0, k0, rapporti0[t] = rapporto(f, inizio)
        livelli0[t] = _livello_flotta(q0, k0, fedelta, blocco)
        da = prima_sett[t] or inizio
        riferimento[t] = f"fine della prima settimana (giorno {sett})" if prima_sett[t] else "giorno 0"
        q, k, r = rapporto(f, da)
        rapporti[t] = r if prima_sett[t] else None
        livelli[t] = _livello_flotta(q, k, fedelta, blocco)
        passo = (f"{t}: esagoni occupati {da['esagoni_occupati']} → {f['esagoni_occupati']}"
                 + (f", km dal centro {da['km_dal_centro_medi']} → {f['km_dal_centro_medi']}" if k is not None else ""))
        vicine.append(passo)
        if livelli[t] != OK:
            strette[t] = passo
    tutte = all(prima_sett.values())
    da_dove = (f"dalla fine della prima settimana (giorno {sett}) alla fine del mese" if tutte else
               "dal giorno 0 alla fine del mese (manca lo stato di fine prima settimana)")
    coda0 = f"; al giorno 0 gli esagoni occupati erano {inizio['esagoni_occupati']}" if tutte else ""
    bloccate = [x for t, x in strette.items() if livelli[t] == FALLITO]
    if bloccate:
        esito1 = FALLITO
        testo1 = (f"{da_dove}: " + "; ".join(bloccate) + f". Sotto le soglie di blocco ({blocco[0]:.0%} degli esagoni "
                  f"occupati, {blocco[1]:.0%} della distanza dal centro): nella realtà i flussi per esagono sono in "
                  "pareggio, una flotta che in un mese si ritira così non esiste e il confronto gemello/oggi non vale"
                  + coda0)
    elif strette:
        esito1 = ATTENZIONE
        testo1 = (f"{da_dove}: " + "; ".join(strette.values()) + ". La flotta simulata si stringe più di quella vera "
                  f"(soglie di fedeltà, dalla telemetria: {fedelta[0]:.0%} degli esagoni e {fedelta[1]:.0%} della distanza "
                  f"dal centro) ma resta sopra le soglie di blocco ({blocco[0]:.0%} e {blocco[1]:.0%})" + coda0)
    else:
        esito1 = OK
        testo1 = f"{da_dove} la flotta tiene la sua forma: " + "; ".join(vicine) + coda0
    out.append({"controllo": "la flotta non collassa", "esito": esito1,
                "misura": {"inizio": inizio, "prima_settimana": prima_sett, "fine": fine, "riferimento": riferimento,
                           "fine_su_prima_settimana": rapporti, "fine_su_inizio": rapporti0,
                           "livello": livelli, "livello_dal_giorno_0": livelli0,
                           "soglie": {"esagoni_quota_minima": fedelta[0], "km_quota_minima": fedelta[1],
                                      "esagoni_quota_blocco": blocco[0], "km_quota_blocco": blocco[1]}},
                "spiegazione": testo1})

    # 2 · La batteria non deriva: quanti VEICOLI finiscono il mese sotto la soglia di noleggio della Scheda, cioè
    # quanti non si possono più noleggiare. DAL 14/12 SERA si conta in veicoli, non in passi: "passi con batteria
    # bassa" in forte aumento sembrava una flotta scarica ed erano due o tre veicoli in tutto. I passi (prima e
    # ultima settimana) e la batteria media restano nella misura, ma non decidono più l'esito.
    soglia = (scheda.get("flotta") or {}).get("soglia_noleggio_permille")
    massimi = rm.get("veicoli_sotto_soglia_noleggio_massimi", 4)
    soc0 = _stato(cartella, "giorno_00_inizio.npz")["soc"]
    passi, batteria, sotto, veicoli = {}, {}, {}, int(len(soc0))
    for t, rs in per.items():
        socF = _stato(cartella, f"giorno_{giorni:02d}_{t}.npz")["soc"]
        passi[t] = {"prima_settimana": round(float(np.mean([float(r["low_battery_steps"]) for r in rs[:sett]])), 1),
                    "ultima_settimana": round(float(np.mean([float(r["low_battery_steps"]) for r in rs[-sett:]])), 1)}
        batteria[t] = {"inizio": round(float(soc0.mean()), 1), "fine": round(float(socF.mean()), 1)}
        if soglia is not None:
            sotto[t] = int((socF < soglia).sum())
    sotto0 = None if soglia is None else int((soc0 < soglia).sum())
    misura2 = {"veicoli_sotto_soglia_noleggio": {"inizio": sotto0, "fine": sotto}, "veicoli": veicoli,
               "soglia_noleggio_permille": soglia, "veicoli_massimi": massimi,
               "passi_batteria_bassa_al_giorno": passi, "batteria_media_permille": batteria}

    def quanti(n: int) -> str:
        return "1 veicolo" if n == 1 else f"{n} veicoli"
    if soglia is None:
        out.append({"controllo": "la batteria non deriva", "esito": NON_VERIFICABILE,
                    "misura": {**misura2, "traiettorie_in_deriva": []},
                    "spiegazione": "la Scheda non dice la soglia di noleggio (`flotta.soglia_noleggio_permille`): i "
                                   "veicoli che finiscono il mese sotto soglia non si possono contare"})
    else:
        deriva = [t for t in sotto if sotto[t] > massimi]
        conto = ", ".join(f"{'piano di oggi' if t == 'oggi' else t} {quanti(n)}" for t, n in sotto.items())
        testo2 = (f"a fine mese sotto la soglia di noleggio ({soglia:g} ‰), su {veicoli} veicoli: {conto} "
                  f"(all'inizio {sotto0}; attenzione oltre {massimi})")
        if deriva:
            testo2 += (". " + " e ".join("il piano di oggi" if t == "oggi" else f"il {t}" for t in deriva)
                       + (" lasciano" if len(deriva) > 1 else " lascia") + " fermi più veicoli di quanti se ne ricaricano "
                       "in un giorno di lavoro"
                       + (". Scegliere il piano guardando solo a domani lascia la flotta scarica" if "gemello" in deriva else ""))
        out.append({"controllo": "la batteria non deriva", "esito": ATTENZIONE if deriva else OK,
                    "misura": {**misura2, "traiettorie_in_deriva": deriva}, "spiegazione": testo2})

    # 3 · Confronto sul mese intero, in CORSE SERVITE AL GIORNO (non in quota servita).
    # Con la domanda per veicolo (Modello città v0.5, chiave `vehicle_exponent`) le richieste nascono solo dove ci
    # sono veicoli: la quota servita è circa 100 % per tutte le traiettorie, lo scarto sparisce dentro il rumore e il
    # verdetto sarebbe "incerto" sempre. Le corse servite si confrontano invece in tutti e due i Modelli città, e sono
    # la stessa grandezza del controllo 4 e del bersaglio reale (corse_reali_al_giorno). La quota resta nella misura.
    # Il conto in euro ha bisogno di due colonne arrivate dopo: `jobs` (gli interventi dell'operatore) e
    # `data` (per sapere quanti giorni lavorati ha il mese, cioe' quanti token sono gia' pagati). Un
    # Archivio scritto prima non le ha: li' il conto in euro esce "non verificabile" invece di rompersi.
    colonne = ["requests", "served", "lost", "op_m", "relocated", "swaps"]
    # `data` dev'esserci E essere piena: in tappa 1 la colonna c'e' ma e' vuota, e senza le date vere non si
    # sa quanti giorni lavorati ha il mese, quindi non si sa nemmeno quanti token sono gia' compresi nel canone.
    manca_per_euro = [k for k in ("jobs", "data")
                      if not all(rs and rs[0].get(k) not in (None, "") for rs in per.values())]
    if "jobs" not in manca_per_euro:
        colonne.append("jobs")
    tot = {t: {k: sum(float(r[k]) for r in rs) for k in colonne} for t, rs in per.items()}
    quota = {t: tot[t]["served"] / max(1.0, tot[t]["requests"]) for t in tot}
    per_giorno = {t: np.array([float(r["served"]) for r in rs]) for t, rs in per.items()}
    corse = {t: float(v.mean()) for t, v in per_giorno.items()}
    diff = per_giorno["gemello"] - per_giorno["oggi"]
    # fascia: errore standard della differenza media tra le giornate
    es = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("nan")
    scarto = corse["gemello"] - corse["oggi"]
    giorni_meglio = int((diff > 0).sum())
    chiaro = abs(scarto) > 2 * es if es == es else False
    out.append({"controllo": DIFFERENZA, "esito": OK if chiaro else ATTENZIONE,
                "misura": {"corse_al_giorno": {t: round(c, 2) for t, c in corse.items()},
                           "scarto_corse_al_giorno": round(scarto, 2), "errore_standard_giornate": round(es, 2),
                           "quota_servita_mese": {t: round(q, 4) for t, q in quota.items()},
                           "giorni_gemello_meglio": giorni_meglio, "totali": tot},
                "spiegazione": (f"sul mese il gemello serve {corse['gemello']:.1f} corse al giorno contro "
                                f"{corse['oggi']:.1f} del piano di oggi (scarto {scarto:+.1f}, fascia ±{2 * es:.1f}; "
                                f"meglio in {giorni_meglio}/{giorni} giorni; quota servita {quota['gemello']:.1%} "
                                f"contro {quota['oggi']:.1%})"
                                + ("" if chiaro else ": differenza dentro il rumore delle giornate"))})

    # 4 · Vicino alla realtà, per tutto il mese: corse servite al giorno dal piano di oggi contro le corse reali del mese.
    # (Non la quota servita: le richieste simulate dipendono dal rumore di FleetTwin, che nel mese mette l'evento
    # serale ogni giorno e nella taratura dei 7 giorni solo il primo: qualche richiesta in più al giorno, quasi tutte perse.)
    mese_n = scheda["mondo"]["scenario"].get("month")
    reali = rif.get("corse_reali_al_giorno", {})
    if mese_n not in reali:
        out.append({"controllo": "vicino alla realtà", "esito": NON_VERIFICABILE, "misura": None,
                    "spiegazione": f"nessun numero di corse reali al giorno per il mese {mese_n}"})
    else:
        rs = per["oggi"]
        c1 = float(np.mean([float(r["served"]) for r in rs[:sett]]))
        cN = float(np.mean([float(r["served"]) for r in rs[-sett:]]))
        reale, tol = float(reali[mese_n]), rif.get("tolleranza_corse_al_giorno", 0.15)
        dentro = lambda c: abs(c - reale) <= tol * reale
        esito = OK if dentro(c1) and dentro(cN) else (ATTENZIONE if dentro(c1) else FALLITO)
        out.append({"controllo": "vicino alla realtà", "esito": esito,
                    "misura": {"corse_al_giorno_prima_settimana": round(c1, 1), "corse_al_giorno_ultima_settimana": round(cN, 1),
                               "corse_reali_al_giorno": reale, "tolleranza": tol},
                    "spiegazione": f"piano di oggi: {c1:.1f} corse al giorno nella prima settimana, {cN:.1f} nell'ultima; "
                                   f"reali {reale:.1f} al giorno (±{tol:.0%})"
                    + ("" if esito == OK else ". Il mese simulato si allontana dalla realtà: il confronto gemello/oggi non vale")})

    # 5 · Il conto in euro. Le corse servite non bastano a dire "il modo migliore di gestire la flotta":
    # il ricavo di una corsa e' piccolo e dove finiscono i veicoli costa, perche' in
    # certi esagoni le rimozioni sono molto piu' probabili. Qui il confronto diventa denaro.
    # Il costo del lavoro e' FISSO al mese, quindi e' uguale per tutte le traiettorie e non le distingue:
    # si mostra, ma lo scarto fra gemello e oggi non lo contiene.
    eco, tariffe_h3, unita = _economia(riferimenti)
    if eco is None or manca_per_euro:
        out.append({"controllo": "il conto in euro", "esito": NON_VERIFICABILE, "misura": None,
                    "spiegazione": ("mancano riferimenti/economia.yaml o riferimenti/rimozioni_per_esagono.csv"
                                    if eco is None else
                                    "mese.csv senza " + " né ".join(
                                        {"jobs": "gli interventi dell'operatore (`jobs`)",
                                         "data": "le date vere (tappa 1)"}[k] for k in manca_per_euro)
                                    + ": il conto in euro vuole il lavoro fatto e i giorni lavorati del mese")})
    else:
        # U e' l'unita' dichiarata dal file: EUR a casa, token su Leonardo. Entra nei numeri e nelle frasi,
        # perche' un conto senza unita' e' il modo piu' facile di leggere il risultato di un altro mondo.
        U = "EUR" if unita == "euro" else unita
        ric, base, tetto = eco["ricavo_per_corsa"], eco["lavoro_mese"], eco["tetto"]
        per_token, tk_int, scarto = eco["costo_token"], eco["token_per_intervento"], eco["scarto"]
        soglia = eco["soglia"]
        if soglia == "capacita_turni":
            # i token dei turni CONTRATTUALI del mese: i token di un turno per i giorni lavorati.
            # Non si usano le ore della Scheda: quelle dicono QUANDO lavora l'operatore, non quanto lo
            # paghiamo.
            tk_turno = eco["token_per_turno"]
            lav_sett = set(scheda["operatore"].get("giorni_lavorati") or range(7))
            n_lav = sum(1 for r in per["oggi"]
                        if r["data"] and date.fromisoformat(r["data"]).weekday() in lav_sett)
            soglia = n_lav * tk_turno
        # IL LAVORO IN TOKEN. L'importo e' fisso fino al canone contrattato e sale fino al tetto solo per il
        # lavoro IN PIU' di quello che il piano di oggi gia' fa: e' li' che un intervento costa davvero.
        token = {t: tot[t]["jobs"] * tk_int for t in per}
        # Gli spostamenti notturni verso un layout sono lavoro dell'operatore come gli altri: se non
        # si contano, il gemello sembra fare piu' corse con lo stesso lavoro mentre ne sta usando il
        # doppio. Stanno in mese.json perche' non sono task della giornata simulata.
        notte = (info.get("spostamenti_notturni") or {}).get("token") or 0
        token["gemello"] += float(notte)
        conto = {}
        for t in per:
            rim = _rimozioni_attese(cartella, giorni, t, tariffe_h3)
            ricavo = tot[t]["served"] * ric
            extra = max(0.0, token[t] - soglia) * per_token
            lavoro = min(tetto, base + extra)
            conto[t] = {"corse": int(tot[t]["served"]), "ricavo": round(ricavo, 0),
                        "token_usati": round(token[t]), "interventi": int(tot[t]["jobs"]),
                        "rimozioni_attese": None if rim != rim else round(rim, 0),
                        "lavoro": round(lavoro, 0),
                        "margine": None if rim != rim else round(ricavo - lavoro - rim, 0)}
        manca = any(c["margine"] is None for c in conto.values())
        if manca:
            out.append({"controllo": "il conto in euro", "esito": NON_VERIFICABILE, "misura": {"conto": conto},
                        "spiegazione": "file di stato di qualche giornata mancanti: il rischio di rimozione non e' calcolabile"})
        else:
            d_corse = conto["gemello"]["corse"] - conto["oggi"]["corse"]
            d_margine = conto["gemello"]["margine"] - conto["oggi"]["margine"]
            d_rim = conto["gemello"]["rimozioni_attese"] - conto["oggi"]["rimozioni_attese"]
            sfonda = [t for t in conto if conto[t]["lavoro"] > tetto - scarto]
            cambia_segno = (d_corse > 0 and d_margine < 0) or (d_corse < 0 and d_margine > 0)
            out.append({"controllo": "il conto in euro",
                        "esito": ATTENZIONE if (cambia_segno or sfonda) else OK,
                        # Questa attenzione, a differenza delle altre, CAMBIA il verdetto: non e' un limite
                        # noto del mondo simulato, e' il risultato che si rovescia o il lavoro che sfonda il
                        # massimale. Un «ok» sopra un margine negativo sarebbe la cosa peggiore che il
                        # Valutatore possa dire.
                        "blocca_verdetto": bool(cambia_segno or sfonda),
                        "misura": {"conto": conto, "unita": unita, "ricavo_per_corsa": round(ric, 4),
                                   "soglia_token_compresi": round(soglia), "tetto": tetto,
                                   "oltre_il_tetto_meno_scarto": sfonda,
                                   "scarto_corse": d_corse, "scarto_margine": round(d_margine, 0),
                                   "scarto_rimozioni": round(d_rim, 0)},
                        "spiegazione": (f"gemello {conto['gemello']['margine']:+.0f} {U} contro "
                                        f"{conto['oggi']['margine']:+.0f} del piano di oggi "
                                        f"(scarto {d_margine:+.0f}; {d_corse:+d} corse a {ric:.2f} {U}, "
                                        f"rischio rimozioni {d_rim:+.0f}, "
                                        f"token {conto['gemello']['token_usati']:.0f} contro "
                                        f"{conto['oggi']['token_usati']:.0f} sui {soglia:.0f} compresi, lavoro "
                                        f"{conto['gemello']['lavoro']:.0f} contro {conto['oggi']['lavoro']:.0f})"
                                        + (f". OLTRE IL TETTO MENO LO SCARTO ({tetto - scarto:.0f} {U}): "
                                           + ", ".join(sfonda) if sfonda else "")
                                        + ((". IL SEGNO SI ROVESCIA: "
                                            + (f"le {abs(d_corse)} corse in {'piu' if d_corse > 0 else 'meno'}"
                                               f" valgono {abs(d_corse) * ric:.0f} {U}, ma il lavoro in piu' ne costa "
                                               f"{conto['gemello']['lavoro'] - conto['oggi']['lavoro']:.0f} "
                                               f"e il rischio rimozioni {d_rim:+.0f}")
                                            ) if cambia_segno else ""))})
    return out


def verdetto_mese(controlli: list) -> dict:
    """Boccia solo l'impossibile: "non credibile" con almeno un controllo fallito; "incerto" se la differenza sul
    mese è dentro il rumore o se un controllo alza un'attenzione che blocca; altrimenti "ok".

    Un'attenzione di solito NON entra nel verdetto: dice che il mondo simulato ha un limite noto, e quei limiti
    si dichiarano accanto al risultato (`limiti_dichiarati`). Fa eccezione il controllo che si marca da solo con
    `blocca_verdetto`: oggi è il conto in euro, dove l'attenzione non è un limite del mondo ma il risultato che
    si rovescia — più corse e meno margine — o il lavoro che sfonda il massimale del contratto."""
    esiti = {c["controllo"]: c["esito"] for c in controlli}
    motivi = [c["spiegazione"] for c in controlli if c["esito"] == FALLITO]
    bloccanti = [c for c in controlli if c["esito"] == ATTENZIONE and c.get("blocca_verdetto")]
    if motivi:
        stato = "non credibile"
    elif esiti[DIFFERENZA] != OK or bloccanti:
        stato = "incerto"
        motivi = ([c["spiegazione"] for c in controlli if c["controllo"] == DIFFERENZA and c["esito"] != OK]
                  + [c["spiegazione"] for c in bloccanti])
    else:
        stato = "ok"
    if esiti["vicino alla realtà"] == NON_VERIFICABILE:
        motivi.append("quota servita reale non disponibile per questo mese e turno")
    return {"stato": stato, "motivi": motivi}


def limiti_dichiarati(controlli: list) -> list:
    """Le attenzioni che non cambiano il verdetto: limiti noti del mondo simulato, scritti accanto al risultato.
    La differenza dentro il rumore non è qui: quella il verdetto lo cambia, ed è il suo motivo."""
    return [{"controllo": c["controllo"], "spiegazione": c["spiegazione"]}
            for c in controlli if c["esito"] == ATTENZIONE and c["controllo"] != DIFFERENZA
            and not c.get("blocca_verdetto")]


def scrivi_md(cartella: Path, info: dict, controlli: list, v: dict, limiti: list, ind: dict | None = None,
              dove: dict | None = None) -> str:
    righe = [f"# Verdetto sul mese · {info['run']}", "",
             f"**{v['stato'].upper()}**" + (": " + "; ".join(v["motivi"]) if v["motivi"] else ""), "",
             f"{info['giorni']} giorni, {len(info['candidati'])} candidati × {info['versioni_di_domani']} versioni di domani per notte, "
             f"metrica `{info['metrica']}`, {info['secondi']} s.", "",
             "| Controllo | Esito | |", "|---|---|---|"]
    righe += [f"| {c['controllo']} | {c['esito']} | {c['spiegazione']} |" for c in controlli]
    righe += indici.righe_md(ind) if ind else []
    righe += dove_perde.righe_md(dove) if dove else []
    righe += ["", "## Limiti dichiarati", "",
              "Attenzioni che non cambiano il verdetto: dove il mondo simulato si allontana da quello vero senza diventare impossibile.", ""]
    righe += [f"- **{x['controllo']}**: {x['spiegazione']}" for x in limiti] or ["- nessuno"]
    righe += ["", "## Limiti della tappa", ""] + [f"- {x}" for x in info.get("limiti") or info.get("limiti_tappa_1") or []]
    righe += ["", f"Archivio: `{cartella}` (mese.csv, notti.csv, stati/)", ""]
    return "\n".join(righe)


def valuta_mese(cartella: Path, riferimenti: Path = RIFERIMENTI_PREDEFINITI) -> dict:
    cartella = Path(cartella).expanduser()
    info, per, scheda = _leggi_mese(cartella)
    rif = yaml.safe_load(Path(riferimenti).read_text())
    controlli = controlli_mese(cartella, info, per, scheda, rif, Path(riferimenti))
    v = verdetto_mese(controlli)
    limiti = limiti_dichiarati(controlli)
    ind = indici.del_mese(cartella, info, per, controlli)
    dove = dove_perde.del_mese(cartella, per)       # si legge e non pesa: il verdetto qui sopra è già scritto
    esito = {"formato_verdetto_mese": FORMATO, "run": info["run"], "riferimenti": str(riferimenti), "verdetto": v,
             "limiti_dichiarati": limiti, "controlli": controlli, "indici": ind, "dove_perde": dove}
    (cartella / "verdetto.json").write_text(json.dumps(esito, indent=2, ensure_ascii=False, default=float))
    (cartella / "verdetto.md").write_text(scrivi_md(cartella, info, controlli, v, limiti, ind, dove))
    return esito


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mese", help="cartella del mese nell'Archivio")
    ap.add_argument("--riferimenti", default=str(RIFERIMENTI_PREDEFINITI))
    args = ap.parse_args(argv)
    valuta_mese(Path(args.mese), Path(args.riferimenti))
    print((Path(args.mese).expanduser() / "verdetto.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
