"""Il Valutatore su più semi: lo stesso mese rifatto con le STESSE variabili e solo il caso diverso.

Riceve le cartelle di più mesi della stessa Scheda — cambiano solo i semi — e scrive `verdetto_semi.md`
e `verdetto_semi.json`. Codice fisso, nessun LLM: le stesse cartelle ricevono sempre lo stesso verdetto.
Non simula e non tocca le cartelle dei mesi: i loro cinque controlli li ricalcola in memoria.

PERCHÉ ESISTE. Il verdetto di un mese solo dice «ok» guardando il rumore fra le sue 30 giornate. Ma un
mese è UNA estrazione: il 13/12 quattro mesi uguali, con i soli semi diversi, hanno dato tre vantaggi diversi
e uno svantaggio, cioè un «ok» e tre no. La domanda giusta non è «questo mese è fuori dal rumore?»
ma «rifacendolo molte volte, in media il gemello fa meglio?».

LA REGOLA è quella dei mesi in `ripetizioni.py` (caso A). Qui una ripetizione è un mese, e tre cose
restano distinte:
  DESCRIZIONE  un mese è VINTO NETTO se la differenza di corse fra gemello e piano di oggi supera il
               rumore di quel mese, PERSO NETTO se sta sotto meno il rumore, altrimenti è PARI. Il rumore
               del mese è `errori_standard` volte l'errore standard della differenza fra le sue giornate:
               la stessa fascia del controllo «differenza sul mese» del mese singolo. I tre conteggi
               escono sempre.
  GIUDIZIO     «ok» se TUTTA la fascia della differenza media fra i mesi è sopra zero; «incerto» se la
               fascia contiene lo zero; «sfavorevole» se è TUTTA sotto zero: allora in media il gemello
               fa peggio del piano di oggi, ed è un risultato, non un dubbio. Accanto c'è sempre la
               media, in corse al giorno e in percento del piano di oggi.
  ALLARME      «non credibile» se i persi netti, oppure i mesi con un controllo fallito, SUPERANO la
               `quota_allarme` dei mesi. Un controllo fallito è qualcosa che nella realtà non può
               succedere; fino alla quota si dichiara fra i limiti, mese per mese, senza cambiare il verdetto.
               FA ECCEZIONE «vicino alla realtà», che qui si giudica sulla MEDIA dei mesi: le corse al
               giorno del piano di oggi nella prima e nell'ultima settimana, in media fra tutti i mesi,
               contro le corse vere, con la stessa tolleranza del mese singolo. Un mese solo guarda una
               settimana di una sola estrazione e la manca anche per caso (14/12: 2 mesi su 20, mentre
               la media dei venti sta dentro); la domanda «il mondo simulato somiglia a quello vero?» è
               sulla media. I mesi che lo falliscono da soli vanno nei limiti dichiarati e NON contano
               per l'allarme. Se fallisce sulla media il verdetto è «non credibile».

IL VERDETTO, in ordine:
  non credibile: scatta l'allarme, o «vicino alla realtà» fallisce sulla media (con qualunque numero
                 di mesi);
  incerto:       i mesi sono meno di `mesi_minimi` (con pochi mesi la fascia non è affidabile), oppure
                 due mesi riusano le stesse estrazioni del caso (vedi sotto), oppure la fascia della
                 media contiene lo zero;
  sfavorevole:   niente di tutto questo, e la fascia della media è tutta sotto zero;
  ok:            niente di tutto questo, e la fascia della media è tutta sopra zero.
Le tre soglie stanno in `riferimenti/milano.yaml`, blocco `piu_semi`, e sono DA CONFERMARE.

Accanto escono gli indici di `indici.py`, come media fra i mesi, e quello che il verdetto non pesa ma va
detto: le attenzioni dei singoli mesi, e in quanti mesi il conto in euro avrebbe fermato il suo «ok».

I SEMI DEVONO ESSERE DISTANTI. Il caso di una giornata vera è deciso dal suo identificativo, che è
`seme_giornata_vera + giorno` (`ftrun/mese.py`; il Simulatore estrae con `counter_hash(seme, …,
identificativo, passo, …)`). Due mesi di 30 giorni con i semi 1 e 2 usano quindi le stesse estrazioni in 29
giorni su 30, solo spostate di un giorno: non sono due ripetizioni indipendenti, e contarle come tali fa
sembrare la fascia più stretta di quanto è. Con semi distanti almeno quanto i giorni del mese (1, 101, 201…)
non c'è nessuna giornata in comune. Il Valutatore lo controlla sugli identificativi delle giornate vere
scritti in mese.csv e su quelli delle versioni di domani (da `seme_notte`): se due mesi ne hanno in comune
il verdetto è «incerto» con quel motivo, perché la fascia vale solo su ripetizioni indipendenti. Vinti
netti, pari e persi netti si contano e si scrivono lo stesso. Con i semi predefiniti di `semi.sbatch` non scatta mai.

Uso:  python -m ftrun.valutatore_semi <mese> <mese> ... [--uscita CARTELLA] [--riferimenti riferimenti/milano.yaml]
      (senza --uscita i due file finiscono nella cartella che contiene il primo mese)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
from pathlib import Path

import yaml

from . import indici, ripetizioni
from .valutatore import ATTENZIONE, FALLITO, NON_VERIFICABILE, OK, RIFERIMENTI_PREDEFINITI
from .valutatore_mese import _leggi_mese, controlli_mese, limiti_dichiarati, verdetto_mese

FORMATO = 2          # 2 dal 14/12 sera: vinti netti / pari / persi netti, giudizio sulla fascia, allarme a quota
# Le sole chiavi della Scheda che possono cambiare fra un mese e l'altro, oltre al nome: il seme della
# giornata «vera» e quello delle versioni di domani (sono le due che `leonardo/semi.sbatch` riscrive).
SEMI = (("mese", "seme_giornata_vera"), ("mese", "seme_notte"))
# Le etichette non sono variabili: le Schede dei semi scritte a mano hanno il seme anche nella descrizione.
ETICHETTE = ("nome", "descrizione")
# Come e dove il motore fa girare un passo: stessi numeri, tempi diversi (lo verifica il giro totale, riga
# per riga). Mesi che differiscono solo qui si contano insieme, ma lo si dichiara fra i limiti.
ESECUZIONE = (("esecuzione", "modalita_motore"), ("esecuzione", "dispositivo"))
# Su Leonardo ogni job gira su una copia del pacchetto dati sul disco del nodo (`leonardo/comune.sh`:
# `mktemp -d .../ftrun.XXXXXX`), quindi lo stesso Modello città ha un percorso diverso a ogni job. Quel
# pezzo di percorso non è una variabile della Scheda: se contasse, una campagna a blocchi di quattro semi
# non si sommerebbe mai (16/12). Il nome del Modello dentro il pacchetto resta, ed è lui che si confronta.
COPIA_SUL_NODO = re.compile(r"^.*/ftrun\.[A-Za-z0-9]{6}/")
TRAIETTORIE = ("gemello", "oggi")
VICINO = "vicino alla realtà"          # il solo controllo del mese che qui si giudica sulla media dei mesi


def _mesi(n: int) -> str:
    return "1 mese" if n == 1 else f"{n} mesi"


class MesiNonConfrontabili(ValueError):
    """Le cartelle non sono lo stesso mese con i soli semi diversi: il conteggio non avrebbe senso."""


def _senza_semi(scheda: dict) -> dict:
    d = copy.deepcopy(scheda)
    for chiave in ETICHETTE:
        d.pop(chiave, None)
    for blocco, chiave in SEMI + ESECUZIONE:
        if isinstance(d.get(blocco), dict):
            d[blocco].pop(chiave, None)
    mondo = d.get("mondo")
    if isinstance(mondo, dict) and isinstance(mondo.get("modello_citta"), str):
        mondo["modello_citta"] = COPIA_SUL_NODO.sub("<copia sul nodo>/", mondo["modello_citta"])
    return d


def _differenze(a, b, dove: str = "") -> list:
    """Dove due Schede differiscono, come percorsi: «flotta.consumo_permille_km: 15 contro 20»."""
    if isinstance(a, dict) and isinstance(b, dict):
        fuori = []
        for k in sorted(set(a) | set(b), key=str):
            fuori += _differenze(a.get(k), b.get(k), f"{dove}.{k}" if dove else str(k))
        return fuori
    return [] if a == b else [f"{dove}: {a!r} contro {b!r}"]


def _nome_comune(nomi: list) -> str:
    senza = {re.sub(r"_(seme|s)\d+$", "", n) for n in nomi}
    return senza.pop() if len(senza) == 1 else (os.path.commonprefix(nomi).rstrip("_-") or "più semi")


def _versioni_di_domani(scheda: dict, info: dict, giorni: int) -> set:
    """Gli identificativi delle versioni di domani che il gemello ha usato per decidere, notte per notte:
    gli stessi di `ftrun/mese.py` (`seme_notte + giorno × versioni …`). Vuoto se la Scheda non li dice."""
    seme, versioni = (scheda.get("mese") or {}).get("seme_notte"), info.get("versioni_di_domani")
    if seme is None or not versioni:
        return set()
    return set(range(int(seme) + int(versioni), int(seme) + (giorni + 1) * int(versioni)))


def estrazioni_in_comune(mesi: list) -> list:
    """Le coppie di mesi che riusano le stesse estrazioni del caso: stessi identificativi fra le giornate vere,
    o fra le versioni di domani, o fra le une e le altre. Per ogni coppia, quante giornate vere e quante in tutto."""
    fuori = []
    for i, a in enumerate(mesi):
        for b in mesi[i + 1:]:
            vere = len(a["_giornate"] & b["_giornate"])
            tutte = len((a["_giornate"] | a["_notti"]) & (b["_giornate"] | b["_notti"]))
            if tutte:
                fuori.append({"mesi": [a["run"], b["run"]], "giornate_vere": vere, "estrazioni": tutte})
    return fuori


def _vicino_del_mese(controlli: list, per: dict, giorni: int) -> dict | None:
    """«Vicino alla realtà» di UN mese, con le due medie non arrotondate: le corse al giorno del piano di
    oggi nella prima e nell'ultima settimana (la stessa finestra di `valutatore_mese`). `None` se per quel
    mese dell'anno non c'è il numero delle corse vere."""
    c = next((x for x in controlli if x["controllo"] == VICINO), None)
    if c is None or not c.get("misura"):
        return None
    sett, oggi = min(7, giorni), [float(r["served"]) for r in per["oggi"]]
    return {"esito": c["esito"], "prima_settimana": sum(oggi[:sett]) / sett, "ultima_settimana": sum(oggi[-sett:]) / sett,
            "reale": c["misura"]["corse_reali_al_giorno"], "tolleranza": c["misura"]["tolleranza"],
            "spiegazione": c["spiegazione"]}


def vicino_sulla_media(mesi: list) -> dict:
    """«Vicino alla realtà» giudicato sulla media dei mesi: stessa misura, stesse corse vere e stessa
    tolleranza del mese singolo, ma la prima e l'ultima settimana sono la media fra tutti i mesi."""
    n, con = len(mesi), [m["vicino_alla_realta"] for m in mesi if m["vicino_alla_realta"]]
    da_soli = [m["run"] for m in mesi if (m["vicino_alla_realta"] or {}).get("esito") == FALLITO]
    if len(con) < n or not n:
        return {"controllo": VICINO, "esito": NON_VERIFICABILE, "misura": None, "mesi_falliti_da_soli": da_soli,
                "spiegazione": "manca il numero delle corse vere al giorno per questo mese dell'anno: il confronto "
                               "con la realtà non si può fare"}
    c1, cN = sum(x["prima_settimana"] for x in con) / n, sum(x["ultima_settimana"] for x in con) / n
    reale, tol = con[0]["reale"], con[0]["tolleranza"]

    def dentro(c: float) -> bool:
        return abs(c - reale) <= tol * reale
    esito = OK if dentro(c1) and dentro(cN) else (ATTENZIONE if dentro(c1) else FALLITO)
    return {"controllo": VICINO, "esito": esito, "mesi_falliti_da_soli": da_soli,
            "misura": {"corse_al_giorno_prima_settimana": c1, "corse_al_giorno_ultima_settimana": cN,
                       "corse_reali_al_giorno": reale, "tolleranza": tol, "mesi": n},
            "spiegazione": f"piano di oggi, media fra {_mesi(n)}: {c1:.1f} corse al giorno nella prima settimana, "
                           f"{cN:.1f} nell'ultima; reali {reale:.1f} al giorno (±{tol:.0%})"
                           + ("" if esito == OK else ". In media il mondo simulato si allontana dalla realtà"
                              + (": il confronto gemello/oggi non vale" if esito == FALLITO else " a fine mese"))}


def leggi_mese(cartella: Path, rif: dict, riferimenti: Path) -> dict:
    """Un mese come ripetizione: le corse delle due traiettorie, i suoi controlli, i suoi indici."""
    cartella = Path(cartella).expanduser()
    if not (cartella / "mese.json").exists():
        raise MesiNonConfrontabili(f"{cartella}: non è la cartella di un mese finito (manca mese.json)")
    info, per, scheda = _leggi_mese(cartella)
    controlli = controlli_mese(cartella, info, per, scheda, rif, riferimenti)
    giorni = int(info["giorni"])
    corse = {t: int(round(sum(float(r["served"]) for r in per[t]))) for t in TRAIETTORIE}
    differenza = corse["gemello"] - corse["oggi"]
    # il rumore del mese: dalla differenza giornata per giornata, come nel controllo «differenza sul mese»
    oggi = {r.get("giorno"): float(r["served"]) for r in per["oggi"]}
    al_giorno = [float(r["served"]) - oggi[r.get("giorno")] for r in per["gemello"] if r.get("giorno") in oggi]
    rumore = ripetizioni.rumore(al_giorno, float(rif["piu_semi"]["errori_standard"]))
    return {"cartella": str(cartella), "run": info["run"], "giorni": giorni,
            "semi": {k: (scheda.get(b) or {}).get(k) for b, k in SEMI},
            "corse": corse, "corse_al_giorno": {t: round(c / giorni, 2) for t, c in corse.items()},
            "differenza_corse": differenza, "differenza_corse_al_giorno": differenza / giorni,
            "rumore_corse_al_giorno": rumore,
            "ripetizione": ripetizioni.esito_netto(differenza / giorni, rumore),
            "verdetto_del_mese": verdetto_mese(controlli)["stato"],
            # «vicino alla realtà» sta a parte: si giudica sulla media dei mesi, non conta per l'allarme
            "falliti": [c["spiegazione"] for c in controlli if c["esito"] == FALLITO and c["controllo"] != VICINO],
            "vicino_alla_realta": _vicino_del_mese(controlli, per, giorni),
            "bloccanti": [c["controllo"] for c in controlli if c["esito"] == ATTENZIONE and c.get("blocca_verdetto")],
            "attenzioni": [x["controllo"] for x in limiti_dichiarati(controlli)],
            "versioni": info.get("versioni") or {},
            "esecuzione": {k: (scheda.get(b) or {}).get(k) for b, k in ESECUZIONE},
            "_giornate": {int(r["giornata"]) for r in per["oggi"] if r.get("giornata") not in (None, "")},
            "_notti": _versioni_di_domani(scheda, info, giorni),
            "_scheda": _senza_semi(scheda), "_indici": indici.del_mese(cartella, info, per, controlli)}


def _stessa_scheda(mesi: list) -> None:
    """Si ferma se i mesi non sono la stessa Scheda, o se due hanno gli stessi semi (sarebbe lo stesso mese
    contato due volte: una ripetizione in più che non è una ripetizione)."""
    prima = mesi[0]
    for m in mesi[1:]:
        diverse = _differenze(prima["_scheda"], m["_scheda"])
        if diverse:
            raise MesiNonConfrontabili(
                f"{m['run']} non è la stessa Scheda di {prima['run']}: fra i mesi possono cambiare solo i semi. "
                "Differiscono:\n  - " + "\n  - ".join(diverse[:12]))
    visti = {}
    for m in mesi:
        chiave = tuple(m["semi"].values())
        if all(x is None for x in chiave):          # una Scheda senza semi scritti: non si può dire
            continue
        if chiave in visti:
            raise MesiNonConfrontabili(f"{m['run']} e {visti[chiave]} hanno gli stessi semi {m['semi']}: "
                                       "è lo stesso mese due volte, non una ripetizione in più")
        visti[chiave] = m["run"]


def _oltre(quanti: int, n: int, quota: float) -> bool:
    """«Superano la quota»: stretto, e sui conteggi (2 su 20 è il 10 % giusto, non oltre)."""
    return bool(n and quanti > quota * n + 1e-9)


def verdetto_semi(mesi: list, r: dict, mesi_minimi: int, comuni: list = (), vicino: dict | None = None) -> dict:
    """Allarme, poi i motivi di incertezza, poi «sfavorevole» o «ok». La media esce sempre, qualunque sia lo
    stato. `vicino` è «vicino alla realtà» sulla media dei mesi (`vicino_sulla_media`)."""
    n, quota = r["totale"], r["quota_allarme"]
    media = {"corse_al_giorno": r["differenza_media"], "percento": r["differenza_media_percento"]}
    con_falliti = [m for m in mesi if m["falliti"]]
    allarmi = []
    if r["allarme"]:
        persi = [m["run"] for m in mesi if m["ripetizione"] == ripetizioni.PERSO_NETTO]
        allarmi.append(f"{_mesi(len(persi))} su {n} ({len(persi) / n:.0%}) persi netti, oltre il {quota:.0%}: lì il "
                       "gemello fa meno corse del piano di oggi più di quanto spieghi il rumore del mese ("
                       + ", ".join(persi) + ")")
    if _oltre(len(con_falliti), n, quota):
        allarmi.append(f"{_mesi(len(con_falliti))} su {n} ({len(con_falliti) / n:.0%}) con un controllo fallito, "
                       f"oltre il {quota:.0%}: " + "; ".join(f"{m['run']}: {x}" for m in con_falliti for x in m["falliti"]))
    if vicino and vicino["esito"] == FALLITO:
        allarmi.append(f"{VICINO}, sulla media dei mesi: {vicino['spiegazione']}")
    if allarmi:
        return {"stato": "non credibile", "motivi": allarmi, "media": media}
    motivi = []
    if comuni:
        peggio = max(comuni, key=lambda c: (c["giornate_vere"], c["estrazioni"]))
        quante = (f"{peggio['giornate_vere']} giornate vere su {mesi[0]['giorni']}" if peggio["giornate_vere"]
                  else f"{peggio['estrazioni']} versioni di domani")
        motivi.append(f"{len(comuni)} coppie di mesi riusano le stesse estrazioni del caso (fino a {quante}: "
                      f"{peggio['mesi'][0]} e {peggio['mesi'][1]}): la fascia della media vale solo su "
                      "ripetizioni indipendenti. Servono semi distanti almeno quanto i giorni del mese (1, 101, 201…)")
    if n < mesi_minimi:
        motivi.append(f"solo {_mesi(n)} (minimo {mesi_minimi}): con pochi mesi la fascia della media non è affidabile")
    f = r["fascia"]
    sotto = (f"la fascia della differenza media è tutta sotto zero (da {f['da']:+.2f} a {f['a']:+.2f} corse al "
             "giorno): in media il gemello fa meno corse del piano di oggi") if f else ""
    if f is None:
        motivi.append("con un mese solo la fascia della differenza media non si calcola")
    elif r["giudizio"] == ripetizioni.INCERTO:
        motivi.append(f"la fascia della differenza media contiene lo zero (da {f['da']:+.2f} a {f['a']:+.2f} corse "
                      "al giorno): non si può dire che il gemello faccia meglio")
    if r["giudizio"] == ripetizioni.SFAVOREVOLE:
        # «sfavorevole» è un giudizio pieno, come «ok»: vuole abbastanza mesi, e indipendenti. Altrimenti la
        # fascia sotto zero si scrive fra i motivi dell'incertezza
        if not motivi:
            return {"stato": "sfavorevole", "motivi": [sotto], "media": media}
        motivi.append(sotto)
    return {"stato": "incerto" if motivi else "ok", "motivi": motivi, "media": media}


def _limiti(mesi: list, quota_allarme: float, vicino: dict) -> list:
    """Quello che il verdetto su più semi non pesa, ma che chi lo legge deve avere davanti."""
    n, fuori = len(mesi), []
    con_falliti = [m for m in mesi if m["falliti"]]
    if con_falliti and not _oltre(len(con_falliti), n, quota_allarme):       # oltre la quota è già il motivo in cima
        fuori.append({"controllo": "controlli falliti nei singoli mesi", "mesi": len(con_falliti),
                      "spiegazione": f"{_mesi(len(con_falliti))} su {n} ({len(con_falliti) / n:.0%}) con un controllo "
                                     f"fallito: non oltre il {quota_allarme:.0%} dei mesi che fa scattare l'allarme, "
                                     "quindi il verdetto non cambia e si dichiara qui. "
                                     + "; ".join(f"{m['run']}: {x}" for m in con_falliti for x in m["falliti"])})
    da_soli = [m for m in mesi if (m["vicino_alla_realta"] or {}).get("esito") == FALLITO]
    if da_soli and vicino["esito"] != FALLITO:                                    # se fallisce la media è già in cima
        fuori.append({"controllo": f"{VICINO}, nei singoli mesi", "mesi": len(da_soli),
                      "spiegazione": f"{_mesi(len(da_soli))} su {n} ({len(da_soli) / n:.0%}) presi da soli lo falliscono ("
                                     + "; ".join(f"{m['run']}: {m['vicino_alla_realta']['prima_settimana']:.1f} corse al "
                                                 f"giorno nella prima settimana, {m['vicino_alla_realta']['ultima_settimana']:.1f} "
                                                 "nell'ultima" for m in da_soli)
                                     + "). Qui il controllo si giudica sulla media dei mesi, quindi non contano per "
                                       "l'allarme. Sulla media: " + vicino["spiegazione"]})
    if vicino["esito"] in (ATTENZIONE, NON_VERIFICABILE):
        fuori.append({"controllo": f"{VICINO}, sulla media dei mesi", "mesi": n,
                      "spiegazione": f"{vicino['esito']}: {vicino['spiegazione']}"})
    for nome in dict.fromkeys(a for m in mesi for a in m["attenzioni"]):
        quanti = sum(1 for m in mesi if nome in m["attenzioni"])
        fuori.append({"controllo": nome, "mesi": quanti,
                      "spiegazione": f"attenzione in {_mesi(quanti)} su {n}: è un limite dichiarato del mondo "
                                     "simulato, non cambia il verdetto (vedi il verdetto.md dei singoli mesi)"})
    for nome in dict.fromkeys(b for m in mesi for b in m["bloccanti"]):
        quanti = sum(1 for m in mesi if nome in m["bloccanti"])
        fuori.append({"controllo": nome, "mesi": quanti,
                      "spiegazione": f"in {_mesi(quanti)} su {n} questa attenzione ferma l'«ok» del singolo mese (il "
                                     "segno si rovescia o il lavoro sfonda il tetto). Il giudizio su più semi conta "
                                     "le corse: il margine medio è nella tabella degli indici, e va letto insieme"})
    modi = sorted({json.dumps(m["esecuzione"], sort_keys=True, ensure_ascii=False) for m in mesi})
    if len(modi) > 1:
        fuori.append({"controllo": "stessa esecuzione", "mesi": n,
                      "spiegazione": "i mesi non sono stati fatti girare tutti allo stesso modo (" + " · ".join(modi)
                                     + "). Il motore dà gli stessi numeri in ogni modalità e su ogni dispositivo: "
                                     "lo verifica il giro totale, non questo Valutatore"})
    versioni = {json.dumps(m["versioni"], sort_keys=True) for m in mesi}
    if len(versioni) > 1:
        fuori.append({"controllo": "stesso codice", "mesi": n,
                      "spiegazione": f"i mesi sono stati fatti con {len(versioni)} versioni diverse del codice "
                                     "(`versioni` in mese.json): «solo il caso diverso» qui non è garantito"})
    return fuori


def scrivi_md(esito: dict) -> str:
    v, r, s, a = esito["verdetto"], esito["ripetizioni"], esito["soglie"], esito["allarme"]
    f = r["fascia"]
    righe = [f"# Verdetto su più semi · {esito['nome']}", "",
             f"**{v['stato'].upper()}** · differenza media {ripetizioni.frase_media(r, r['unita'])}"
             + (": " + "; ".join(v["motivi"]) if v["motivi"] else ""), "",
             f"La stessa Scheda, {_mesi(r['totale'])}: cambiano solo i semi (la giornata vera e le versioni di "
             "domani), tutto il resto è uguale.", "",
             "## La regola", "",
             "Una ripetizione è un mese intero. **Descrizione**: un mese è vinto netto se la differenza di corse "
             "fra gemello e piano di oggi supera il rumore di quel mese, perso netto se sta sotto meno il rumore, "
             f"altrimenti è pari. Il rumore del mese è {s['errori_standard']:g} errori standard della differenza fra le sue "
             "giornate. **Giudizio**: «ok» se tutta la fascia della differenza media fra i mesi è sopra zero, "
             "«incerto» se la fascia contiene lo zero, «sfavorevole» se è tutta sotto zero. **Allarme**: «non "
             "credibile» se i persi netti, oppure i mesi con un controllo fallito, superano il "
             f"{s['quota_allarme']:.0%} dei mesi. «Vicino alla realtà» fa eccezione: si giudica sulla media dei mesi, e i "
             f"mesi che lo falliscono da soli non contano per l'allarme. Sotto i {s['mesi_minimi']} mesi il verdetto resta "
             f"«incerto» comunque. Soglie {s['stato']}.", "",
             "| Vinti netti | Pari | Persi netti | Totale | Differenza media | In percento | Fascia | Giudizio |",
             "|---|---|---|---|---|---|---|---|",
             f"| {r['vinti_netti']} | {r['pari']} | {r['persi_netti']} | {r['totale']} | "
             f"{r['differenza_media']:+.2f} corse al giorno | "
             + (f"{r['differenza_media_percento']:+.1f}% del piano di oggi" if r["differenza_media_percento"] is not None
                else "non disponibile") + " | "
             + (f"da {f['da']:+.2f} a {f['a']:+.2f} (minimo {f['minimo']:+.2f}, massimo {f['massimo']:+.2f})"
                if f else "non calcolabile con un mese solo")
             + " | " + ("tutta sopra zero" if r["fascia_sopra_zero"] else "tutta sotto zero" if r["fascia_sotto_zero"]
                        else "contiene lo zero" if f else "non calcolabile") + " |", "",
             f"La fascia è la differenza media più e meno {s['errori_standard']:g} errori standard fra i mesi. Il percento è "
             "sulle corse al giorno del piano di oggi, in media fra i mesi."
             + ("" if r["indipendenti"] else " **I mesi non sono indipendenti** (vedi il motivo in cima): il "
                "conteggio qui sopra è scritto lo stesso, ma non basta per un «ok»."), "",
             f"**Allarme** (scatta oltre il {s['quota_allarme']:.0%} dei mesi): persi netti {a['persi_netti']} su "
             f"{r['totale']}; mesi con un controllo fallito, «vicino alla realtà» escluso, "
             f"{a['mesi_con_controllo_fallito']} su {r['totale']}. " + ("**Scatta.**" if a["scatta"] else "Non scatta."), "",
             f"**Vicino alla realtà, sulla media dei mesi**: {esito['vicino_alla_realta']['esito']}. "
             f"{esito['vicino_alla_realta']['spiegazione'][0].upper()}{esito['vicino_alla_realta']['spiegazione'][1:]}."
             + (f" Presi da soli lo falliscono {_mesi(a['mesi_con_vicino_fallito_da_soli'])} su {r['totale']}: "
                "stanno fra i limiti dichiarati e non contano per l'allarme."
                if a["mesi_con_vicino_fallito_da_soli"] else ""), "",
             "## Mese per mese", "",
             "| Mese | Seme giornata vera | Seme notte | Gemello | Piano di oggi | Differenza | Rumore del mese (±) | Ripetizione | Verdetto del mese |",
             "|---|---|---|---|---|---|---|---|---|"]
    righe += [f"| {m['run']} | {m['semi']['seme_giornata_vera']} | {m['semi']['seme_notte']} | "
              f"{m['corse_al_giorno']['gemello']:.2f} | {m['corse_al_giorno']['oggi']:.2f} | "
              f"{m['differenza_corse_al_giorno']:+.2f} | "
              + (f"{m['rumore_corse_al_giorno']:.2f}" if m["rumore_corse_al_giorno"] is not None else "non misurabile")
              + f" | {m['ripetizione']} | {m['verdetto_del_mese']} |"
              for m in esito["mesi"]]
    righe += ["", "Corse servite al giorno, sul mese intero."]
    righe += indici.righe_md(esito["indici"], titolo="Indici (media fra i mesi)")
    righe += ["", "## Limiti dichiarati", "",
              "Quello che questo verdetto non pesa, ma va detto insieme al risultato.", ""]
    righe += [f"- **{x['controllo']}**: {x['spiegazione']}" for x in esito["limiti_dichiarati"]] or ["- nessuno"]
    righe += ["", "Cartelle: " + ", ".join(f"`{m['cartella']}`" for m in esito["mesi"]), ""]
    return "\n".join(righe)


CHIAVI_SOGLIE = ("errori_standard", "quota_allarme", "mesi_minimi")


def valuta_semi(cartelle, uscita: Path | None = None, riferimenti: Path = RIFERIMENTI_PREDEFINITI) -> dict:
    cartelle = list(dict.fromkeys(Path(c).expanduser() for c in cartelle))
    if not cartelle:
        raise MesiNonConfrontabili("nessuna cartella di mese")
    rif = yaml.safe_load(Path(riferimenti).read_text())
    mancano = [k for k in CHIAVI_SOGLIE if k not in (rif.get("piu_semi") or {})]
    if mancano:
        raise KeyError(f"{riferimenti}: nel blocco `piu_semi` manca {', '.join(mancano)} "
                       f"(servono {', '.join(CHIAVI_SOGLIE)})")
    es, quota, mesi_minimi = (float(rif["piu_semi"]["errori_standard"]), float(rif["piu_semi"]["quota_allarme"]),
                              int(rif["piu_semi"]["mesi_minimi"]))
    mesi = [leggi_mese(c, rif, Path(riferimenti)) for c in cartelle]
    # ordine fisso, qualunque sia quello della riga di comando: stesse cartelle, stesso file
    mesi.sort(key=lambda m: (m["semi"]["seme_giornata_vera"] or 0, m["semi"]["seme_notte"] or 0, m["run"]))
    _stessa_scheda(mesi)
    giorni = sum(m["giorni"] for m in mesi)
    r = ripetizioni.giudica([m["differenza_corse_al_giorno"] for m in mesi], [m["rumore_corse_al_giorno"] for m in mesi],
                            es, quota, base=sum(m["corse"]["oggi"] for m in mesi) / giorni if giorni else None)
    comuni = estrazioni_in_comune(mesi)
    con_falliti = sum(1 for m in mesi if m["falliti"])
    vicino = vicino_sulla_media(mesi)
    v = verdetto_semi(mesi, r, mesi_minimi, comuni, vicino)
    esito = {"formato_verdetto_semi": FORMATO, "nome": _nome_comune([m["run"] for m in mesi]),
             "riferimenti": str(riferimenti), "verdetto": v,
             "ripetizioni": {**r, "unita": "corse al giorno", "indipendenti": not comuni,
                             "estrazioni_in_comune": comuni,
                             "regola": "vinto netto / perso netto se la differenza supera il rumore del mese, "
                                       "altrimenti pari; ok se tutta la fascia della media è sopra zero, "
                                       "sfavorevole se è tutta sotto, incerto se contiene lo zero; non credibile "
                                       "se i persi netti o i mesi con un controllo fallito superano la quota di "
                                       "allarme, o se «vicino alla realtà» fallisce sulla media dei mesi"},
             "allarme": {"quota": quota, "persi_netti": r["persi_netti"], "mesi_con_controllo_fallito": con_falliti,
                         "mesi_con_vicino_fallito_da_soli": len(vicino["mesi_falliti_da_soli"]),
                         "scatta": r["allarme"] or _oltre(con_falliti, len(mesi), quota)},
             "vicino_alla_realta": vicino,
             "soglie": {"errori_standard": es, "quota_allarme": quota, "mesi_minimi": mesi_minimi,
                        "stato": "da confermare"},
             "indici": indici.media_fra_i_mesi([m["_indici"] for m in mesi]),
             "limiti_dichiarati": _limiti(mesi, quota, vicino),
             "mesi": [{k: v for k, v in m.items() if not k.startswith("_")} for m in mesi]}
    uscita = Path(uscita).expanduser() if uscita else cartelle[0].parent
    uscita.mkdir(parents=True, exist_ok=True)
    (uscita / "verdetto_semi.json").write_text(json.dumps(esito, indent=2, ensure_ascii=False, default=float))
    (uscita / "verdetto_semi.md").write_text(scrivi_md(esito))
    return esito


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesi", nargs="+", help="le cartelle dei mesi nell'Archivio: stessa Scheda, semi diversi")
    ap.add_argument("--uscita", help="dove scrivere verdetto_semi.md e .json (predefinita: accanto al primo mese)")
    ap.add_argument("--riferimenti", default=str(RIFERIMENTI_PREDEFINITI))
    args = ap.parse_args(argv)
    uscita = Path(args.uscita or Path(args.mesi[0]).expanduser().parent).expanduser()
    try:
        valuta_semi(args.mesi, uscita, Path(args.riferimenti))
    except MesiNonConfrontabili as e:
        print(f"FERMO: {e}", file=sys.stderr)
        return 1
    print((uscita / "verdetto_semi.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
