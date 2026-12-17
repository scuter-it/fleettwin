"""Il Valutatore: Verifica di credibilità e Analisi dei vincitori su un run archiviato.

Codice fisso, nessun LLM: gli stessi risultati ricevono sempre lo stesso verdetto.
Legge l'Archivio (formato D) e i numeri di riferimento (riferimenti/milano.yaml),
scrive verdetto.json e verdetto.md nella cartella del run.

Uso:  python -m ftrun.valutatore ~/FleetTwin_dati/archivio/<run> [--riferimenti riferimenti/milano.yaml]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from ftrun import fronte
from . import ripetizioni
from .archivio import leggi_run

FORMATO = 1
# I riferimenti sono un dato, non codice: dal 15/12 sul cluster stanno nel pacchetto effimero
# dello $SCRATCH, non accanto al codice. FTRUN_RIFERIMENTI dice dove, come FTRUN_BASE e
# FTRUN_MODELLO_CITTA per gli altri. Serve anche a `layout.py` e `ricerca_layout.py`, che usano
# questo percorso direttamente e che l'opzione --riferimenti non raggiungerebbe.
RIFERIMENTI_PREDEFINITI = Path(os.environ.get("FTRUN_RIFERIMENTI")
                               or Path(__file__).resolve().parents[1] / "riferimenti" / "milano.yaml")
OK, ATTENZIONE, FALLITO, NON_VERIFICABILE = "ok", "attenzione", "fallito", "non verificabile"
# Obiettivo della Scheda → metrica derivata e verso (massimizzare)
OBIETTIVI = {"service": "service_rate", "turnover": "turnover", "moved": "moved_per_shift_h",
             "margin": "margin_month"}
REGOLE_PIANO = re.compile(r"opp(?P<opp>\d+)_idle(?P<idle>\d+)h_(?P<target>centre|demand)_(?P<pen>strict|soft)")


def _regole(nome: str) -> dict:
    """Le quattro regole di un piano della griglia, lette dal nome; il piano di oggi ha i valori base."""
    if nome == "baseline":
        return {"opp": "400", "idle": "48", "target": "centre", "pen": "strict"}
    m = REGOLE_PIANO.fullmatch(nome)
    return m.groupdict() if m else {}


def domanda_per_veicolo(scheda: dict) -> bool | None:
    """True se il Modello città del run fa crescere le richieste con i veicoli presenti (chiave `vehicle_exponent`,
    Modello città v0.5 e ramo FleetTwin prova/domanda-per-veicolo). None quando il file dello scenario non è
    raggiungibile da qui: il verdetto si legge spesso su un'altra macchina rispetto a quella che ha fatto il run."""
    try:
        from .adattatore import file_scenario
        f = file_scenario(scheda)
        if not f.exists():
            return None
        with np.load(f, allow_pickle=False) as z:
            return "vehicle_exponent" in z.files
    except Exception:
        return None


def cattura_utenti(scheda: dict) -> float | None:
    """Quanto vale `q` nel Modello città del run: la probabilità che un utente con davanti un veicolo lo prenda
    (chiave `capture_q`, schema 4). 1 quando il file è schema 3, None quando il file non è raggiungibile da qui."""
    try:
        from .adattatore import file_scenario
        f = file_scenario(scheda)
        if not f.exists():
            return None
        with np.load(f, allow_pickle=False) as z:
            return round(float(z["capture_q"]), 4) if "capture_q" in z.files else 1.0
    except Exception:
        return None


def _differenze_taratura(taratura: dict, scheda: dict) -> list:
    """Le impostazioni del run diverse da quelle con cui è stato tarato il riferimento."""
    attuali = {"giorni_di_fila": scheda["mondo"]["giornate"]["giorni_di_fila"],
               "rumore_fleettwin": bool(scheda["mondo"]["giornate"].get("rumore_fleettwin", True)),
               "batterie_furgone": scheda["operatore"]["batterie_furgone"]}
    per_veicolo = domanda_per_veicolo(scheda)
    if per_veicolo is not None:
        attuali["domanda_per_veicolo"] = per_veicolo
    q = cattura_utenti(scheda)
    if q is not None:
        attuali["cattura_utenti"] = q
    return [f"{k} = {v} (qui {attuali[k]})" for k, v in taratura.items() if k in attuali and attuali[k] != v]


def _in_intervallo(x, lo_hi) -> bool:
    lo, hi = lo_hi
    return lo <= x <= hi


def verifica_credibilita(run: dict, rif: dict) -> list:
    """I cinque controlli. Ogni voce: nome, esito, misura, spiegazione."""
    info, g, scheda = run["info"], run["grezzi"], run["scheda"]
    der, M = g["derivate"], len(g["giornate"])
    i_base = g["candidati"].index("baseline")
    controlli = []

    # 1 · Vicino alla realtà
    month = scheda["mondo"]["scenario"].get("month")
    turno = [list(map(float, t)) for t in scheda["operatore"]["turni"]]
    reali = [r for r in rif.get("quota_servita_reale", [])
             if r["month"] == month and [list(map(float, r["turno"]))] == turno]
    quota_sim = float(der["service_rate"][i_base].mean())
    if not reali:
        controlli.append({"controllo": "vicino alla realtà", "esito": NON_VERIFICABILE,
                          "misura": {"quota_servita_simulata": round(quota_sim, 4)},
                          "spiegazione": f"nessun riferimento reale per il mese {month} e il turno {turno}"})
    elif _differenze_taratura(reali[0].get("taratura", {}), scheda):
        diff = _differenze_taratura(reali[0]["taratura"], scheda)
        controlli.append({"controllo": "vicino alla realtà", "esito": NON_VERIFICABILE,
                          "misura": {"quota_servita_simulata": round(quota_sim, 4), "reale": reali[0]["valore"],
                                     "impostazioni_diverse": diff},
                          "spiegazione": (f"piano di oggi: quota servita simulata {quota_sim:.1%}; il riferimento reale "
                                          f"({reali[0]['valore'][0]:.0%}–{reali[0]['valore'][1]:.0%}) è confrontabile solo con "
                                          + ", ".join(diff))})
    else:
        lo, hi = reali[0]["valore"]
        tol = rif.get("tolleranza_quota_servita", 0.05)
        scarto = 0.0 if lo <= quota_sim <= hi else min(abs(quota_sim - lo), abs(quota_sim - hi))
        esito = OK if scarto == 0 else (ATTENZIONE if scarto <= tol else FALLITO)
        controlli.append({"controllo": "vicino alla realtà", "esito": esito,
                          "misura": {"quota_servita_simulata": round(quota_sim, 4), "reale": [lo, hi],
                                     "scarto": round(scarto, 4), "fonte": reali[0].get("fonte", "")},
                          "spiegazione": f"piano di oggi: quota servita simulata {quota_sim:.1%}, reale {lo:.0%}–{hi:.0%}"})

    # 2 · Differenza reale (giornata per giornata contro il piano di oggi). La regola è quella delle
    # giornate in `ripetizioni.py` (caso B): vinte, pari e perse contate separate, i pari dalla parte del
    # candidato, e la differenza media deve restare positiva. Fino al 14/12 un pari contava come persa.
    # (I mesi hanno una regola loro, caso A: una giornata sola non ha un rumore suo, un mese sì.)
    metrica = OBIETTIVI[scheda["obiettivo"]["metrica"]]
    if metrica not in der:
        controlli.append({"controllo": "differenza reale", "esito": NON_VERIFICABILE, "misura": {},
                          "spiegazione": f"la metrica {metrica} non è nell'Archivio (manca l'economia nella Scheda?)"})
        reali_cand = []
    else:
        quota = rif["verdetto"]["quota_giornate_migliori"]
        reali_cand, dettagli = [], {}
        for k, nome in enumerate(g["candidati"]):
            if k == i_base:
                continue
            d = der[metrica][k] - der[metrica][i_base]
            r = ripetizioni.conta(d.tolist(), quota)
            dettagli[nome] = {"scarto_medio": round(float(d.mean()), 5),
                              "scarto_p10": round(float(torch.quantile(d, 0.1)), 5),
                              "scarto_p90": round(float(torch.quantile(d, 0.9)), 5),
                              "vinte": r["vinte"], "pari": r["pari"], "perse": r["perse"],
                              "quota_giornate_migliori": round(r["vinte"] / max(1, M), 3),
                              "quota_vinte_o_pari": round(r["quota_vinte_o_pari"], 3), "reale": r["passa"]}
            if dettagli[nome]["reale"]:
                reali_cand.append(nome)
        esito = OK if reali_cand else ATTENZIONE
        controlli.append({"controllo": "differenza reale", "esito": esito,
                          "misura": {"metrica": metrica, "candidati": dettagli,
                                     "regola": "(vinte + pari) / giornate ≥ quota e scarto medio > 0"},
                          "spiegazione": ((f"{len(reali_cand)} candidati reggono" if reali_cand else "nessun candidato regge")
                                          + f" contro il piano di oggi in almeno il {quota:.0%} delle {M} giornate "
                                            "(vinte o pari) con uno scarto medio positivo")})

    # 3 · Dentro ciò che conosciamo
    oss, fuori = rif["osservato"], []
    v = scheda["flotta"]["veicoli"]
    if not _in_intervallo(v, oss["veicoli"]):
        fuori.append(f"flotta {v} fuori da {oss['veicoli']}")
    if month not in oss["mesi"]:
        fuori.append(f"mese {month} non osservato")
    area = scheda["mondo"]["scenario"].get("service_area", "observed")
    if area != oss["area_servizio"]:
        fuori.append(f"area di servizio '{area}' (estrapolazione)")
    ds = scheda["mondo"]["scenario"].get("demand_scale", 1.0)
    if not _in_intervallo(ds, oss["demand_scale"]):
        fuori.append(f"moltiplicatore della domanda {ds} senza storico")
    if turno not in [[list(map(float, t))] for t in oss["turni"]] and [t for t in turno] not in [[list(map(float, t))] for t in oss["turni"]]:
        if turno[0] not in [list(map(float, t)) for t in oss["turni"]]:
            fuori.append(f"turno {turno} non osservato")
    controlli.append({"controllo": "dentro ciò che conosciamo", "esito": OK if not fuori else ATTENZIONE,
                      "misura": {"fuori": fuori},
                      "spiegazione": "tutti i valori entro i dati osservati" if not fuori else "; ".join(fuori)})

    # 4 · Lavoro plausibile
    lav = rif["lavoro"]
    ore = info["esecuzione"]["ore_turno_per_giornata"]
    giorni = max(info["dimensioni"]["passi"] * scheda["esecuzione"]["passo_secondi"] / 86400.0, 1e-9)
    interventi_g = float(der["interventions_per_shift_h"][i_base].mean()) * ore / giorni
    km_g = float(der["op_km"][i_base].mean()) / giorni
    lo, hi = lav["interventi_al_giorno_reali"]
    rapporto = interventi_g / hi
    esito = OK if rapporto <= lav["fattore_massimo"] else (FALLITO if rapporto > 3 else ATTENZIONE)
    if km_g > lav["km_furgone_al_giorno_massimo"]:
        esito = FALLITO if esito == FALLITO else ATTENZIONE
    controlli.append({"controllo": "lavoro plausibile", "esito": esito,
                      "misura": {"interventi_al_giorno_simulati": round(interventi_g, 2), "reali": [lo, hi],
                                 "km_furgone_al_giorno": round(km_g, 1)},
                      "spiegazione": f"piano di oggi: {interventi_g:.1f} interventi al giorno contro {lo}–{hi} reali "
                                     f"({rapporto:.1f}×), {km_g:.0f} km di furgone al giorno"})

    # 5 · Ipotesi in gioco
    ipotesi = list(rif.get("ipotesi_non_calibrate", []))
    if info.get("rumore_fleettwin"):
        ipotesi.append("rumore di FleetTwin acceso: ±30% casuale sulla domanda e un evento serale in un quarto delle giornate")
    ipotesi += [f"non applicato: {x}" for x in info.get("non_applicato", [])]
    controlli.append({"controllo": "ipotesi in gioco", "esito": ATTENZIONE if ipotesi else OK,
                      "misura": {"ipotesi": ipotesi},
                      "spiegazione": f"{len(ipotesi)} ipotesi non calibrate o non applicate (elencate)"})
    return controlli


def analisi_vincitori(run: dict, rif: dict, controlli: list) -> dict:
    g, scheda = run["grezzi"], run["scheda"]
    der = g["derivate"]
    metrica = OBIETTIVI[scheda["obiettivo"]["metrica"]]
    if metrica not in der:
        return {"metrica": metrica, "vincitori": [], "schema_comune": {}, "spiegazione": "metrica non disponibile"}
    medie = der[metrica].mean(1)
    ordine = sorted(range(len(g["candidati"])), key=lambda k: -float(medie[k]))
    migliore = ordine[0]
    quota = rif["verdetto"]["quota_giornate_migliori"]
    # Vincitori: il migliore più quelli che il migliore NON batte in almeno `quota` delle giornate
    vincitori = [migliore]
    for k in ordine[1:]:
        d = der[metrica][migliore] - der[metrica][k]
        if float((d > 0).double().mean()) < quota:
            vincitori.append(k)
    nomi = [g["candidati"][k] for k in vincitori]
    # Schema comune: per ogni regola, quanto è condivisa tra i vincitori rispetto a tutti i candidati
    tutte = [_regole(n) for n in g["candidati"]]
    vinc = [_regole(g["candidati"][k]) for k in vincitori]
    schema = {}
    for regola in ("opp", "idle", "target", "pen"):
        valori = [r.get(regola) for r in vinc if r.get(regola)]
        if not valori:
            continue
        piu_comune = max(set(valori), key=valori.count)
        quota_vinc = valori.count(piu_comune) / len(valori)
        tutti = [r.get(regola) for r in tutte if r.get(regola)]
        quota_tutti = tutti.count(piu_comune) / len(tutti) if tutti else 0
        schema[regola] = {"valore": piu_comune, "quota_tra_i_vincitori": round(quota_vinc, 2),
                          "quota_tra_tutti": round(quota_tutti, 2),
                          "distintivo": bool(quota_vinc >= 0.8 and quota_vinc > quota_tutti + 0.2)}
    nomi_regole = {"opp": "cambio batteria facoltativo sotto (‰)", "idle": "spostamento dopo ore di fermo",
                   "target": "spostamento verso (centre = centro, demand = domanda)", "pen": "priorità tra task (strict = rigida)"}
    distintive = [f"{nomi_regole[r]}: {v['valore']}" for r, v in schema.items() if v["distintivo"]]
    if len(vincitori) == 1:
        spieg = f"un vincitore netto: {nomi[0]} ({metrica} medio {float(medie[migliore]):.4f})"
    else:
        spieg = f"{len(vincitori)} candidati quasi a pari merito (il migliore non li batte nel {quota:.0%} delle giornate)"
        spieg += "; in comune: " + "; ".join(distintive) if distintive else "; nessuna regola distintiva"
    return {"metrica": metrica, "vincitori": nomi, "miglior_valore_medio": round(float(medie[migliore]), 5),
            "piano_di_oggi_medio": round(float(medie[g["candidati"].index("baseline")]), 5),
            "schema_comune": schema, "regole_distintive": distintive, "spiegazione": spieg}


def verdetto(run: dict, rif: dict, controlli: list, vincitori: dict) -> dict:
    esiti = {c["controllo"]: c["esito"] for c in controlli}
    M = len(run["grezzi"]["giornate"])
    motivi = []
    if esiti["vicino alla realtà"] == FALLITO or esiti["lavoro plausibile"] == FALLITO:
        stato = "non credibile"
        motivi = [c["spiegazione"] for c in controlli if c["esito"] == FALLITO]
    else:
        stato = "ok"
        if M < rif["verdetto"]["giornate_minime"]:
            stato, motivi = "incerto", [f"solo {M} giornate (minimo {rif['verdetto']['giornate_minime']})"]
        if esiti["differenza reale"] != OK:
            stato = "incerto"
            motivi.append(next(c["spiegazione"] for c in controlli if c["controllo"] == "differenza reale"))
        if esiti["vicino alla realtà"] == NON_VERIFICABILE:
            motivi.append("quota servita reale non disponibile per questo mese e turno")
        if esiti["dentro ciò che conosciamo"] == ATTENZIONE:
            motivi.append("fuori dai dati osservati: " + "; ".join(next(c["misura"]["fuori"] for c in controlli
                                                                      if c["controllo"] == "dentro ciò che conosciamo")))
    proposta = None
    if stato == "incerto":
        proposta = f"rilanciare con {2 * M} giornate (al massimo {rif['verdetto']['rilanci_massimi']} rilanci)"
    return {"stato": stato, "motivi": motivi, "proposta": proposta,
            "numeri": None if stato == "non credibile" else {
                "metrica": vincitori["metrica"], "piano_di_oggi": vincitori["piano_di_oggi_medio"],
                "migliore": vincitori["miglior_valore_medio"], "vincitori": vincitori["vincitori"]}}


def analisi_fronte(run: dict, rif: dict) -> dict:
    """Il fronte dei non battuti su piu' obiettivi, accanto al vincitore su uno solo.

    Non sostituisce l'analisi dei vincitori: la affianca. Quella dice chi vince sulla
    metrica scelta, questa dice quali candidati nessun altro batte su tutti gli assi
    insieme — cioe' quali scambi restano da decidere a una persona.
    """
    der = run["grezzi"]["derivate"]
    obiettivi = fronte.obiettivi_disponibili(der)
    if len(obiettivi) < 2:
        return {"saltato": "serve piu' di un obiettivo fra quelli derivati "
                           f"(ci sono: {', '.join(sorted(der))})"}
    quota = rif["verdetto"]["quota_giornate_migliori"]
    f = fronte.fronte(der, obiettivi, quota, len(run["grezzi"]["candidati"]))
    f["nomi"] = [run["grezzi"]["candidati"][k] for k in f["non_battuti"]]
    return f


def scrivi_md(run: dict, controlli: list, vincitori: dict, v: dict, front: dict | None = None) -> str:
    info = run["info"]
    righe = [f"# Verdetto · {info['run']}", "",
             f"**{v['stato'].upper()}**" + (": " + "; ".join(v["motivi"]) if v["motivi"] else ""), ""]
    if v["proposta"]:
        righe += [f"Proposta: {v['proposta']}", ""]
    righe += ["## Verifica di credibilità", "", "| Controllo | Esito | |", "|---|---|---|"]
    for c in controlli:
        righe.append(f"| {c['controllo']} | {c['esito']} | {c['spiegazione']} |")
    righe += ["", "## Analisi dei vincitori", "", vincitori["spiegazione"], ""]
    if v["numeri"]:
        n = v["numeri"]
        righe += [f"- metrica: `{n['metrica']}`; piano di oggi {n['piano_di_oggi']}, migliore {n['migliore']}",
                  f"- vincitori: {', '.join(n['vincitori'])}", ""]
    else:
        righe += ["Nessun numero: il run non è credibile (vedi i controlli falliti).", ""]
    if front is not None:
        righe += ["", "## Il fronte dei non battuti", ""]
        if front.get("saltato"):
            righe += [f"Non calcolato: {front['saltato']}.", ""]
        else:
            assi = ", ".join(f"`{m}` ({fronte.ITALIANO.get(m, m)})" for m in front["obiettivi"])
            righe += [f"Su {len(front['obiettivi'])} obiettivi insieme — {assi} — "
                      f"**{len(front['non_battuti'])} candidati su {front['candidati']}** "
                      "non sono battuti da nessun altro su tutti gli assi.", ""]
            righe += [f"- {n}" for n in front["nomi"][:12]]
            if len(front["nomi"]) > 12:
                righe.append(f"- …e altri {len(front['nomi']) - 12}")
            righe += ["", "Il confronto e' appaiato giornata per giornata e **non conta i pareggi**: "
                      "due candidati danno spesso lo stesso identico valore, e quelle giornate non "
                      "dicono chi dei due e' meglio.", ""]
            righe += [f"> {a}" for a in front["avvisi"]]
            if front["avvisi"]:
                righe.append("")
    ip = next(c for c in controlli if c["controllo"] == "ipotesi in gioco")["misura"]["ipotesi"]
    righe += ["## Su cosa si regge", ""] + [f"- {x}" for x in ip]
    righe += ["", "## Dove guardare", "", f"- Archivio: `{run['cartella']}` (risultati.csv, riassunto.csv, esagoni.csv, grezzi.pt)",
              f"- Scheda: `scheda.yaml`; codice: fleettwin {info['versioni']['fleettwin']}, fleettwin-run {info['versioni']['fleettwin_run']}", ""]
    return "\n".join(righe)


def valuta(cartella: Path, riferimenti: Path = RIFERIMENTI_PREDEFINITI) -> dict:
    run = leggi_run(cartella)
    run["scheda"] = yaml.safe_load((run["cartella"] / "scheda.yaml").read_text())
    riferimenti = Path(riferimenti)
    if not riferimenti.exists():
        # Dal 15/12 i riferimenti sono un dato, non codice: sul cluster stanno nel pacchetto
        # effimero dello $SCRATCH di chi lancia, non accanto al codice, e il job li passa con
        # --riferimenti. Senza di loro non c'e' verdetto: meglio dirlo che uscire con una traccia.
        raise FileNotFoundError(
            f"riferimenti non trovati: {riferimenti}\n"
            "Il Valutatore non puo' dare un verdetto senza. Su Leonardo i riferimenti stanno nel\n"
            "pacchetto dati dello $SCRATCH e il job li passa con --riferimenti: se il pacchetto e'\n"
            "gia' stato ripulito, rilancia il giro.\n"
            "Per far girare il codice senza i numeri veri — verdetti che non vogliono dire\n"
            "niente, ed e' il loro scopo — ci sono i riferimenti segnaposto:\n"
            "  FTRUN_RIFERIMENTI=riferimenti/segnaposto/milano.yaml\n"
            "Non ci ripiego da solo: dei numeri finti si deve sapere che sono finti.")
    rif = yaml.safe_load(riferimenti.read_text())
    controlli = verifica_credibilita(run, rif)
    vinc = analisi_vincitori(run, rif, controlli)
    v = verdetto(run, rif, controlli, vinc)
    esito = {"formato_verdetto": FORMATO, "run": run["info"]["run"], "riferimenti": str(riferimenti),
             "verdetto": v, "credibilita": controlli, "vincitori": vinc}
    (run["cartella"] / "verdetto.json").write_text(json.dumps(esito, indent=2, ensure_ascii=False))
    front = analisi_fronte(run, rif)
    (run["cartella"] / "verdetto.md").write_text(scrivi_md(run, controlli, vinc, v, front))
    return esito


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="cartella del run nell'Archivio")
    ap.add_argument("--riferimenti", default=str(RIFERIMENTI_PREDEFINITI))
    args = ap.parse_args(argv)
    try:
        esito = valuta(Path(args.run).expanduser(), Path(args.riferimenti))
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    print((Path(args.run).expanduser() / "verdetto.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
