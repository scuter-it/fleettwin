"""Dove il gemello perde richieste: esagono per esagono e ora per ora, contro il piano di oggi.

Il verdetto sul mese dice QUANTO il gemello guadagna e se il guadagno regge. Non dice DOVE: un mese
può chiudere in attivo e avere un quartiere, o un'ora della sera, in cui il gemello lascia a piedi più
persone del piano di oggi. Questa sezione lo mostra. L'idea viene dalla demo della mentor NVIDIA del
16/12 (`exception_demo/explain.py`), dove però i dati erano sintetici e il giudizio era suo; qui i dati
sono quelli del mese e il giudizio resta del Valutatore.

SI LEGGE E NON PESA. Come gli indici di `indici.py`: esce accanto al verdetto, in `verdetto.json`
(chiave `dove_perde`) e in `verdetto.md`, e nessun controllo la guarda. Un mese senza il file ha lo
stesso verdetto di prima, con la sezione «non disponibile».

IL FILE. `ftrun.mese` salva `perse_ora_esagono.npz` nella cartella del mese (formato del mese 3):
  perse        [giorni, 2, ore, esagoni], interi: le richieste rimaste senza veicolo nella giornata
               VERA di ogni giorno, per le due traiettorie nell'ordine di `traiettorie`
  traiettorie  ("gemello", "oggi")
  esagoni      gli indici H3, nell'ordine del mondo
Le ore si contano dall'inizio della giornata simulata. Pesa poco: 30 giorni e trecento esagoni sono meno
di mezzo milione di numeri, quasi tutti zero. Le versioni di domani provate la notte NON ci sono:
quelle sono 36 piani per 64 versioni, e servono a scegliere, non a raccontare com'è andata.

GLI AMBITI. I numeri sono medie al giorno dentro un ambito, e gli ambiti sono al più due:
  tutto il mese                             sempre;
  giorni in cui il gemello fa meno corse    solo se ce ne sono: è lì che si cerca dove ha perso.
Lo scarto è gemello − piano di oggi: positivo vuol dire che il gemello ne perde di più.

LE SIGLE. Ogni esagono ha una sigla, `H000`, `H001`…, che è la sua posizione nel mondo. L'indice H3
dice dov'è l'esagono in città e la sigla no: è la sigla che può uscire da questa macchina (pagina,
motore linguistico), l'H3 resta nell'Archivio.

COSA NON DICE. Dice dove le richieste restano senza veicolo, non perché. Per la causa servirebbero i
veicoli disponibili esagono per esagono e ora per ora, e l'Archivio non li tiene. E i giorni di un mese
non sono ripetizioni indipendenti: ogni giorno parte dallo stato lasciato dal precedente.

Uso:  python -m ftrun.dove_perde ~/FleetTwin_dati/archivio/<mese>      (stampa la sezione, non scrive niente)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

FILE = "perse_ora_esagono.npz"
TRAIETTORIE = ("gemello", "oggi")
NON_DISPONIBILE = "non disponibile"
QUANTI = 5          # quante righe nelle classifiche
CIFRE = 4
TUTTO, PERSI = "tutto il mese", "giorni in cui il gemello fa meno corse"


def sigla(posizione: int) -> str:
    return f"H{posizione:03d}"


def salva(cartella: Path, perse: dict, esagoni) -> Path:
    """Scrive il file. `perse[traiettoria]` è una lista, un elemento per giorno, di tabelle [ore, esagoni]."""
    tabella = np.stack([np.stack([np.asarray(giorno) for giorno in perse[t]]) for t in TRAIETTORIE], axis=1)
    f = Path(cartella) / FILE
    np.savez_compressed(f, perse=tabella.astype(np.int32), traiettorie=np.array(TRAIETTORIE),
                        esagoni=np.array([str(e) for e in esagoni]))
    return f


def leggi(cartella: Path) -> dict | None:
    """Il contenuto del file, o None se il mese è stato girato prima che esistesse."""
    f = Path(cartella).expanduser() / FILE
    if not f.is_file():
        return None
    with np.load(f, allow_pickle=False) as z:
        return {"perse": z["perse"].astype(np.int64), "traiettorie": [str(t) for t in z["traiettorie"]],
                "esagoni": [str(e) for e in z["esagoni"]]}


def _colonna(per: dict, nome: str, giorni: int) -> dict | None:
    """Una colonna di mese.csv giorno per giorno, per traiettoria; None se manca o non ha tutti i giorni."""
    try:
        fuori = {t: [int(float(r[nome])) for r in sorted(per[t], key=lambda r: int(r["giorno"]))] for t in TRAIETTORIE}
    except (KeyError, TypeError, ValueError):
        return None
    return fuori if all(len(v) == giorni for v in fuori.values()) else None


def _voce(gemello: float, oggi: float) -> dict:
    return {"gemello": round(float(gemello), CIFRE), "oggi": round(float(oggi), CIFRE),
            "scarto": round(float(gemello - oggi), CIFRE)}


def _ambito(nome: str, giorni: list, perse: np.ndarray, esagoni: list) -> dict:
    """Le medie al giorno sui `giorni` dati (posizioni da 0) e le classifiche."""
    g, o = perse[giorni].mean(axis=0)                       # [ore, esagoni] ciascuna
    ore, celle = g.shape
    per_esagono = [{"sigla": sigla(c), "esagono": esagoni[c], **_voce(g[:, c].sum(), o[:, c].sum())}
                   for c in range(celle)]
    per_ora = [{"ora": h, **_voce(g[h].sum(), o[h].sum())} for h in range(ore)]
    incroci = [{"sigla": sigla(c), "esagono": esagoni[c], "ora": h, **_voce(g[h, c], o[h, c])}
               for h in range(ore) for c in range(celle) if g[h, c] > o[h, c]]

    def peggiori(righe):                                     # dove il gemello ne perde di più
        return sorted((r for r in righe if r["scarto"] > 0),
                      key=lambda r: (-r["scarto"], r.get("sigla", ""), r.get("ora", -1)))[:QUANTI]

    migliori = sorted((r for r in per_esagono if r["scarto"] < 0), key=lambda r: (r["scarto"], r["sigla"]))[:QUANTI]
    return {"ambito": nome, "giorni": [d + 1 for d in giorni], "quanti_giorni": len(giorni),
            "totale": _voce(g.sum(), o.sum()),
            "esagoni_peggiori": peggiori(per_esagono), "esagoni_migliori": migliori,
            "ore_peggiori": peggiori(per_ora), "esagono_ora_peggiori": peggiori(incroci),
            "per_esagono": per_esagono, "per_ora": per_ora}


def del_mese(cartella: Path, per: dict) -> dict:
    """La sezione per `verdetto.json`. `per` sono le righe di mese.csv per traiettoria (`_leggi_mese`)."""
    z = leggi(cartella)
    if z is None:
        return {"disponibile": False,
                "nota": f"{NON_DISPONIBILE}: manca {FILE}. Il mese è stato girato prima che `ftrun.mese` lo "
                        "salvasse (formato del mese 3): per averlo va rigirato."}
    perse, esagoni = z["perse"], z["esagoni"]
    giorni, _, ore, celle = perse.shape
    corse, lost, richieste = (_colonna(per, c, giorni) for c in ("served", "lost", "requests"))
    quadra = None if lost is None else all(int(perse[d, i].sum()) == lost[t][d]
                                           for i, t in enumerate(TRAIETTORIE) for d in range(giorni))
    stessa_domanda = None if richieste is None else richieste["gemello"] == richieste["oggi"]
    persi = [d for d in range(giorni) if corse["gemello"][d] < corse["oggi"][d]] if corse else []
    ambiti = [_ambito(TUTTO, list(range(giorni)), perse, esagoni)]
    if persi:
        ambiti.append(_ambito(PERSI, persi, perse, esagoni))

    note = ["Dice dove le richieste restano senza veicolo, non perché: i veicoli disponibili esagono per "
            "esagono e ora per ora non sono nell'Archivio."]
    if stessa_domanda:
        note.append("Le richieste dei due piani sono le stesse giorno per giorno: una richiesta persa in più "
                    "è una corsa in meno.")
    elif stessa_domanda is False:
        note.append("Le richieste dei due piani NON sono le stesse in tutti i giorni: una parte dello scarto "
                    "viene da richieste arrivate in più o in meno, non dal servizio.")
    note.append("I giorni di un mese non sono ripetizioni indipendenti: ogni giorno parte dallo stato "
                "lasciato dal precedente.")
    if quadra is False:
        note.append(f"ATTENZIONE: le perse di {FILE} non tornano con la colonna `lost` di mese.csv. "
                    "I due file non vengono dallo stesso mese: la sezione non va letta.")
    return {"disponibile": True, "giorni": giorni, "ore": ore, "esagoni": celle,
            "unita": "richieste perse al giorno, media sui giorni dell'ambito; scarto = gemello − piano di oggi",
            "quadra_con_mese_csv": quadra, "stessa_domanda": stessa_domanda, "ambiti": ambiti, "note": note}


def _fascia(ora: int) -> str:
    return f"{ora:02d}–{ora + 1:02d}"


def righe_md(dp: dict, titolo: str = "Dove il gemello perde richieste") -> list:
    """La sezione per `verdetto.md`."""
    righe = ["", f"## {titolo}", ""]
    if not dp.get("disponibile"):
        return righe + [dp.get("nota", NON_DISPONIBILE)]
    righe += ["Si legge, non entra nel verdetto. Richieste rimaste senza veicolo, in media al giorno. Lo scarto è "
              "gemello − piano di oggi: positivo vuol dire che il gemello ne perde di più."]
    for a in dp["ambiti"]:
        t = a["totale"]
        quali = "" if a["ambito"] == TUTTO else ": " + ", ".join(str(d) for d in a["giorni"])
        righe += ["", f"**{a['ambito'].capitalize()}** ({a['quanti_giorni']} giorni{quali}): gemello {t['gemello']:.2f}, "
                      f"piano di oggi {t['oggi']:.2f}, scarto {t['scarto']:+.2f}."]
        if not a["esagono_ora_peggiori"]:
            righe += ["", "In nessun esagono e in nessuna ora il gemello ne perde più del piano di oggi."]
            continue
        righe += ["", "| Esagono | Ora | Gemello | Piano di oggi | Scarto |", "|---|---|---|---|---|"]
        righe += [f"| {r['sigla']} `{r['esagono']}` | {_fascia(r['ora'])} | {r['gemello']:.2f} | {r['oggi']:.2f} | "
                  f"{r['scarto']:+.2f} |" for r in a["esagono_ora_peggiori"]]
        if a["ambito"] != TUTTO:
            continue
        if a["ore_peggiori"]:
            righe += ["", "Ore in cui ne perde di più, su tutta la città: "
                      + ", ".join(f"{_fascia(r['ora'])} ({r['scarto']:+.2f})" for r in a["ore_peggiori"]) + "."]
        for nome, chiave in (("Esagoni in cui ne perde di più", "esagoni_peggiori"),
                             ("Esagoni in cui ne perde di meno", "esagoni_migliori")):
            if a[chiave]:
                righe += ["", f"{nome}, sulla giornata intera: "
                          + ", ".join(f"{r['sigla']} ({r['scarto']:+.2f})" for r in a[chiave]) + "."]
    return righe + [""] + [f"- {n}" for n in dp["note"]]


def main(argv=None) -> int:
    import csv

    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    cartella = Path(argv[0]).expanduser()
    righe = list(csv.DictReader(open(cartella / "mese.csv")))
    per = {t: [r for r in righe if r["traiettoria"] == t] for t in TRAIETTORIE}
    print("\n".join(righe_md(del_mese(cartella, per))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
