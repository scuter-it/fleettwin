"""Ricerca layout: proponi disposizioni, simulale sulle stesse giornate, tieni le migliori, varia.

`ftrun.layout` costruisce QUATTRO disposizioni da regole dichiarate. Non e' una ricerca: sono quattro
ipotesi scritte a mano. Questo modulo cerca davvero, e lo fa dentro i vincoli dell'operatore.

COSA CERCA. Un layout e' un vettore di interi lungo quanto gli esagoni: quanti veicoli stanno in
ciascuno a inizio giornata, somma pari alla flotta. Si parte dalle quattro regole (il 14/12 `netta` e
`domanda` facevano gia' meglio del piano di oggi) e si varia in locale:
spostare un veicolo da un esagono a un altro. Partire da un punto buono e muoversi attorno rende molto
piu' probabile un risultato onesto di quanto non faccia partire a caso.

COME SCEGLIE, e perche' in due tempi. Il 14/12 abbiamo misurato che quattro layout confrontati su
quattro versioni di domani fanno PEGGIO di un solo layout fisso: con tante alternative e pochi
campioni, chi vince spesso e' stato fortunato, non buono. Qui il vincitore non si sceglie mai sul
campione su cui e' stato classificato: si setaccia su un primo gruppo di giornate, si rivalutano i
finalisti su un gruppo DIVERSO, e si tiene il vincitore del secondo.

COSA NON PUO' FARE. Una ricerca sfrutta tutto cio' che nel modello e' gratis, quindi i vincoli vanno
dichiarati prima del generatore, non dopo:
  - solo esagoni dentro l'area di servizio (fuori la domanda e' zero: ammucchiarci veicoli e' gratis);
  - niente esagoni chiusi (oggi nessun veicolo ci finisce per fortuna, non per costruzione);
  - un tetto di veicoli per esagono, se si vuole;
  - e, se si da' `--max-spostamenti`, solo disposizioni raggiungibili dallo stato di partenza con quel
    numero di spostamenti: senza, il risultato e' un limite superiore, non un piano.

IL PUNTEGGIO E' IN EURO, NON IN CORSE. Il 14/12: togliendo il tetto agli spostamenti il gemello fa
piu' corse al giorno e perde soldi a fine mese. Chi ottimizza le corse ottimizza la cosa sbagliata.
Nel setaccio il punteggio e' approssimato - corse servite x ricavo, meno il rischio di rimozione del
posto dove i veicoli stanno fermi - perche' deve essere veloce. La conferma vera e' un mese intero
giudicato dal Valutatore, ed e' li' che il conto e' esatto.

Uso:
    python -m ftrun.ricerca_layout --scheda esempi/scheda_demo_finale.yaml \\
        --stato ~/FleetTwin_dati/demo-17/demo_finale/stati/giorno_00_inizio.npz \\
        --uscita riferimenti/layout/cercata.npz
"""

from __future__ import annotations

import os
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fleettwin.kpi import derived  # noqa: F401  (tenuto: utile a chi estende il punteggio)

from . import adattatore, stato as F
from .layout import _resti_piu_grandi
from .mese import _simula
from .scheda import leggi
from .valutatore import RIFERIMENTI_PREDEFINITI
from .valutatore_mese import _economia

FORMATO_RICERCA = 1


# ------------------------------------------------------------------ i vincoli, prima del generatore

def vincoli(world, modello: Path | None = None) -> dict:
    """Dove si possono mettere veicoli, e quanto rende ogni esagono. Nient'altro e' permesso."""
    f = Path(modello).expanduser() if modello else None
    dentro = np.ones(len(world.cells), dtype=bool)
    domanda = np.ones(len(world.cells), dtype=float)
    if f and f.exists():
        with np.load(f, allow_pickle=False) as z:
            if [str(c) for c in z["cells"]] != [str(c) for c in world.cells]:
                raise ValueError("il Modello citta' e il mondo non hanno gli stessi esagoni")
            dentro = z["service_area"].astype(bool)
            domanda = z["latent_requests_hourly"][0].sum(axis=0).astype(float)
    chiusi = np.zeros(len(world.cells), dtype=bool)
    for nome in ("closed", "closed_cells", "is_closed"):
        c = getattr(world, nome, None)
        if c is not None:
            chiusi = np.asarray(c).astype(bool).ravel()[: len(world.cells)]
            break
    ammessi = dentro & ~chiusi
    par, tariffe, unita = _economia(RIFERIMENTI_PREDEFINITI)
    media = float(np.mean(list(tariffe.values()))) if tariffe else 0.0
    rimozione = np.array([tariffe.get(str(c), media) for c in world.cells]) if par else np.zeros(len(world.cells))
    return {"ammessi": ammessi, "domanda": domanda, "unita": unita if par else "nessuna",
            "ricavo_per_corsa": float(par["ricavo_per_corsa"]) if par else 1.0,
            "rimozione_per_veicolo_giorno": rimozione, "chiusi": int(chiusi.sum())}


def valido(quanti: np.ndarray, v: dict, flotta: int, massimo_per_esagono: int | None = None) -> str | None:
    """None se la disposizione e' ammessa; altrimenti il motivo, in chiaro."""
    if quanti.sum() != flotta:
        return f"i veicoli sono {int(quanti.sum())} invece di {flotta}"
    if (quanti < 0).any():
        return "un esagono ha un numero di veicoli negativo"
    fuori = int(quanti[~v["ammessi"]].sum())
    if fuori:
        return f"{fuori} veicoli fuori dall'area di servizio o in esagoni chiusi"
    if massimo_per_esagono is not None and int(quanti.max()) > massimo_per_esagono:
        return f"un esagono ne ha {int(quanti.max())}, il tetto e' {massimo_per_esagono}"
    return None


def da_muovere(quanti: np.ndarray, cell: torch.Tensor, n_celle: int) -> int:
    """Quanti veicoli deve spostare l'operatore per passare dallo stato attuale a questa disposizione."""
    ora = np.bincount(np.asarray(cell.cpu(), dtype=np.int64), minlength=n_celle)[:n_celle]
    return int(np.clip(quanti - ora, 0, None).sum())


# ------------------------------------------------------------------ il generatore

def varia(quanti: np.ndarray, v: dict, rng: np.random.Generator, mosse: int = 3) -> np.ndarray:
    """Una variante locale: sposta `mosse` veicoli da dove sono a un esagono ammesso.

    La destinazione si pesca con peso proporzionale alla domanda, non a caso: su qualche centinaio di esagoni, pescare
    uniformemente vuol dire spendere quasi tutte le varianti su posti dove non passa nessuno."""
    nuovo = quanti.copy()
    ammessi = np.flatnonzero(v["ammessi"])
    peso = v["domanda"][ammessi]
    peso = peso / peso.sum() if peso.sum() > 0 else None
    for _ in range(mosse):
        pieni = np.flatnonzero(nuovo > 0)
        if pieni.size == 0:
            break
        da = int(rng.choice(pieni))
        a = int(rng.choice(ammessi, p=peso))
        if a == da:
            continue
        nuovo[da] -= 1
        nuovo[a] += 1
    return nuovo


def da_regola(pesi: np.ndarray, v: dict, flotta: int) -> np.ndarray:
    """Una disposizione di partenza da un vettore di pesi, azzerato fuori dagli esagoni ammessi."""
    return _resti_piu_grandi(np.where(v["ammessi"], np.clip(pesi, 0, None), 0.0), flotta)


# ------------------------------------------------------------------ il punteggio

def _stato_con(base: dict, quanti: np.ndarray) -> dict:
    s = dict(base)
    s["cell"] = torch.from_numpy(np.repeat(np.arange(len(quanti)), quanti).astype(np.int64))
    return s


def punteggia(world, base: dict, candidati: list, piano, semi: list, v: dict,
              dispositivo: str = "cpu", modo: dict | None = None) -> np.ndarray:
    """Il valore in euro al giorno di ogni disposizione, sulle stesse giornate per tutte.

    Approssimato apposta: corse x ricavo meno il rischio di rimozione di dove i veicoli stanno. Serve a
    ORDINARE in fretta, non a dichiarare un numero: quello lo fa il Valutatore su un mese intero."""
    giorni = world.n_steps * world.step_seconds / 86400.0
    out = []
    for quanti in candidati:
        F.applica(world, _stato_con(base, quanti))
        esito = _simula(world, [piano], semi, dispositivo, modo=modo)
        corse = float(esito["kpi"]["served"].double().mean())
        rimozioni = float((quanti * v["rimozione_per_veicolo_giorno"]).sum())
        out.append((corse * v["ricavo_per_corsa"] - rimozioni * giorni) / max(giorni, 1e-9))
    return np.array(out)


# ------------------------------------------------------------------ la ricerca

def cerca(scheda, stato_f: Path, tornate: int = 6, per_tornata: int = 24, tieni: int = 4,
          giornate: int = 6, mosse: int = 3, seme: int = 0, max_spostamenti: int | None = None,
          massimo_per_esagono: int | None = None, stampa=print) -> dict:
    rng = np.random.default_rng(seme)
    world = adattatore.costruisci_mondo(scheda)
    v = vincoli(world, adattatore.file_scenario(scheda))
    flotta = int(world.n_vehicles)
    modo = adattatore.modalita(scheda)
    disp = scheda["esecuzione"]["dispositivo"]
    piano = adattatore.piano_di_oggi(scheda)

    with np.load(Path(stato_f).expanduser(), allow_pickle=False) as z:
        base = {c: torch.from_numpy(z[c].astype(np.int64)) for c in F.COLONNE}
    partenza = [da_regola(p, v, flotta) for p in _pesi_di_partenza(world, v, flotta)]

    # Due gruppi di giornate DIVERSI: si setaccia sul primo e si decide sul secondo, mai sullo stesso.
    setaccio = list(range(seme * 1000 + 1, seme * 1000 + 1 + giornate))
    prova = list(range(seme * 1000 + 501, seme * 1000 + 501 + giornate))

    def ammessi(lista):
        buoni = []
        for q in lista:
            if valido(q, v, flotta, massimo_per_esagono):
                continue
            if max_spostamenti is not None and da_muovere(q, base["cell"], len(world.cells)) > max_spostamenti:
                continue
            buoni.append(q)
        return buoni

    migliori = ammessi(partenza)
    if not migliori:
        raise ValueError("nessuna disposizione di partenza rispetta i vincoli")
    storia, t0 = [], time.perf_counter()
    for t in range(1, tornate + 1):
        proposte = list(migliori)
        while len(proposte) < per_tornata:
            proposte += ammessi([varia(migliori[rng.integers(len(migliori))], v, rng, mosse)])
        proposte = proposte[:per_tornata]
        punti = punteggia(world, base, proposte, piano, setaccio, v, disp, modo)
        ordine = np.argsort(-punti)[:tieni]
        migliori = [proposte[i] for i in ordine]
        storia.append({"tornata": t, "migliore": float(punti[ordine[0]]), "provate": len(proposte)})
        stampa(f"  tornata {t}: {len(proposte)} disposizioni, migliore {punti[ordine[0]]:.1f} "
               f"{v['unita']} al giorno  [{time.perf_counter() - t0:.0f} s]")

    # Il secondo tempo: i finalisti su giornate che non hanno mai visto.
    finali = punteggia(world, base, migliori, piano, prova, v, disp, modo)
    vincitore = int(np.argmax(finali))
    stampa(f"  conferma su giornate nuove: {', '.join(f'{x:.1f}' for x in finali)} "
           f"-> vince il {vincitore + 1}° dei finalisti")
    q = migliori[vincitore]
    return {"formato_ricerca": FORMATO_RICERCA, "quanti": q, "world": world, "base": base,
            "punteggio_setaccio": float(punteggia(world, base, [q], piano, setaccio, v, disp, modo)[0]),
            "punteggio_prova": float(finali[vincitore]), "unita": v["unita"], "storia": storia,
            "da_muovere": da_muovere(q, base["cell"], len(world.cells)),
            "esagoni_occupati": int((q > 0).sum()), "massimo_in_uno": int(q.max()),
            "esagoni_chiusi_esclusi": v["chiusi"], "secondi": round(time.perf_counter() - t0, 1)}


def _pesi_di_partenza(world, v: dict, flotta: int) -> list:
    """Le quattro regole dichiarate, piu' lo stato osservato: cinque punti da cui muoversi."""
    d = v["domanda"]
    netta = d * v["ricavo_per_corsa"] - v["rimozione_per_veicolo_giorno"]
    ora = np.bincount(np.asarray(world.init["cell"].cpu(), dtype=np.int64), minlength=len(world.cells)).astype(float)
    return [d, np.sqrt(d), np.clip(netta, 0, None), ora + 1e-9, np.ones_like(d)]



def _uscita_predefinita(coda: str) -> str:
    """Dove finiscono i layout che nascono qui.

    Sul cluster NON possono finire ne' accanto al codice (e' $WORK, condiviso con le altre
    squadre) ne' nella copia sul nodo (la cancella il `trap` a fine job, e i layout cercati
    devono sopravvivere: e' l'eccezione dichiarata). Vanno negli esiti dello $SCRATCH.
    Sul portatile FTRUN_ESITI non c'e' e vale il percorso di sempre.
    """
    esiti = os.environ.get("FTRUN_ESITI")
    return f"{esiti}/layout-cercati{coda}" if esiti else f"riferimenti/layout{coda}"

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scheda", required=True)
    ap.add_argument("--stato", required=True, help="stato di partenza (formato F)")
    ap.add_argument("--uscita", default=_uscita_predefinita("/cercata.npz"))
    ap.add_argument("--tornate", type=int, default=6)
    ap.add_argument("--per-tornata", type=int, default=24)
    ap.add_argument("--giornate", type=int, default=6)
    ap.add_argument("--mosse", type=int, default=3)
    ap.add_argument("--seme", type=int, default=0)
    ap.add_argument("--max-spostamenti", type=int, default=None,
                    help="scarta le disposizioni che richiedono piu' spostamenti di questi")
    ap.add_argument("--massimo-per-esagono", type=int, default=None)
    ap.add_argument("--modello-citta", default=None)
    a = ap.parse_args(argv)
    scheda = leggi(a.scheda, modello_citta=a.modello_citta)
    print(f"Ricerca layout da {a.stato}: {a.tornate} tornate x {a.per_tornata} disposizioni, "
          f"{a.giornate} giornate per punteggio")
    r = cerca(scheda, Path(a.stato), tornate=a.tornate, per_tornata=a.per_tornata, giornate=a.giornate,
              mosse=a.mosse, seme=a.seme, max_spostamenti=a.max_spostamenti,
              massimo_per_esagono=a.massimo_per_esagono)
    uscita = Path(a.uscita).expanduser()
    uscita.parent.mkdir(parents=True, exist_ok=True)
    F.salva(uscita, _stato_con(r["base"], r["quanti"]), r["world"].cells, istante="layout cercato",
            origine=f"ftrun.ricerca_layout seme={a.seme} da {Path(a.stato).name}")
    rapporto = {k: v for k, v in r.items() if k not in ("quanti", "world", "base")}
    uscita.with_suffix(".json").write_text(json.dumps(rapporto, indent=2, ensure_ascii=False))
    print(f"  {r['esagoni_occupati']} esagoni occupati, massimo {r['massimo_in_uno']} in uno, "
          f"{r['da_muovere']} veicoli da spostare per arrivarci")
    print(f"  scritto {uscita} e {uscita.with_suffix('.json').name} ({r['secondi']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
