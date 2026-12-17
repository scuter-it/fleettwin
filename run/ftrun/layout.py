"""Ricerca layout, prima versione: QUATTRO REGOLE DICHIARATE, non una ricerca.

Un layout e' una disposizione della flotta a inizio giornata: dove stanno i veicoli, nient'altro.
Finora il mese confrontava solo PIANI (le regole dell'operatore) su un'unica disposizione, quella
osservata; la frase della demo pero' e' «a parita' di flotta, questa disposizione serve piu' corse»,
e per dirla servono disposizioni da confrontare. Questo modulo le costruisce.

Non ottimizza niente: ogni regola e' un'IPOTESI su dove vadano i veicoli, e il mese le mette alla
prova una contro l'altra. Le quattro:

  domanda      · veicoli proporzionali alla domanda attesa dell'esagono (la lettura ovvia)
  diffusa      · proporzionali alla RADICE della domanda: stessa forma, piu' larga. Serve a vedere
                 se il limite «la flotta si concentra» costa corse o no
  zone_bonus   · proporzionali al bonus: la regola che gli operatori usano davvero
  netta        · domanda meno il rischio di rimozione dell'esagono, in euro: la prima disposizione
                 che tiene conto di quanto costa parcheggiare li' (riferimenti/rimozioni_per_esagono.csv)

I veicoli si assegnano con il metodo dei resti piu' grandi, solo dentro l'area di servizio, e si
parte sempre dallo stato vero: cambia `cell`, tutto il resto del veicolo (batteria, fermo, guasto,
occupato) resta com'e'. Cosi' il confronto isola la disposizione.

Uso:  python -m ftrun.layout --stato archivio/.../stati/giorno_00_inizio.npz --uscita riferimenti/layout
"""

from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import torch

from . import stato as F
from .valutatore import RIFERIMENTI_PREDEFINITI
from .valutatore_mese import _economia

MODELLO = Path("~/FleetTwin_dati/modello-citta/days/anno_base.npz")


def _resti_piu_grandi(pesi: np.ndarray, totale: int) -> np.ndarray:
    """Distribuisce `totale` veicoli interi secondo `pesi` (il metodo dei resti piu' grandi)."""
    if pesi.sum() <= 0:
        raise ValueError("pesi tutti a zero")
    esatti = pesi / pesi.sum() * totale
    interi = np.floor(esatti).astype(np.int64)
    resti = esatti - interi
    mancano = totale - int(interi.sum())
    if mancano > 0:
        interi[np.argsort(-resti)[:mancano]] += 1
    return interi


def _economia_e_rimozioni(celle: list) -> tuple[float, np.ndarray]:
    """Ricavo di una corsa e rischio di rimozione per veicolo-giorno fermo in ogni esagono.

    L'UNITA' NON CONTA, e per questo non e' scritta qui: a casa i due numeri sono in euro, su Leonardo
    in token (`ftrun.offusca`), e la regola «netta» li sottrae uno all'altro, quindi il layout che ne
    esce e' lo stesso. Senza i file, il rischio e' zero e resta la sola domanda: lo dice `pesi`."""
    par, tariffe, _ = _economia(RIFERIMENTI_PREDEFINITI)
    if par is None:
        return 0.0, np.zeros(len(celle))
    media = float(np.mean(list(tariffe.values()))) if tariffe else 0.0
    return par["ricavo_per_corsa"], np.array([tariffe.get(c, media) for c in celle])


def regole(modello: Path) -> dict:
    """I pesi per esagono di ogni regola, gia' azzerati fuori dall'area di servizio."""
    with np.load(Path(modello).expanduser(), allow_pickle=False) as z:
        celle = [str(c) for c in z["cells"]]
        dentro = z["service_area"].astype(bool)
        # domanda attesa di un giorno feriale: le richieste latenti sommate sulle 24 ore
        domanda = z["latent_requests_hourly"][0].sum(axis=0)
        bonus = z["bonus_pct"].astype(float)
        cattura = float(z["capture_q"])
    corse = domanda * cattura                      # corse al giorno che l'esagono puo' dare
    ricavo, rimozione = _economia_e_rimozioni(celle)
    netta = corse * ricavo - rimozione
    pesi = {"domanda": domanda,
            "diffusa": np.sqrt(domanda),
            "zone_bonus": bonus,
            "netta": np.clip(netta, 0, None)}
    return celle, {n: np.where(dentro, p, 0.0) for n, p in pesi.items()}


def costruisci(stato_f: Path, uscita: Path, modello: Path = MODELLO) -> list[Path]:
    uscita = Path(uscita).expanduser()
    uscita.mkdir(parents=True, exist_ok=True)
    with np.load(Path(stato_f).expanduser(), allow_pickle=False) as z:
        celle_stato = [str(c) for c in z["cells"]]
        base = {c: torch.from_numpy(z[c].astype(np.int64)) for c in F.COLONNE}
    celle, pesi = regole(modello)
    if celle_stato != celle:
        raise ValueError("lo stato di partenza e il Modello citta' non hanno gli stessi esagoni")
    n = int(base["cell"].shape[0])
    fatti = []
    for nome, p in pesi.items():
        quanti = _resti_piu_grandi(p, n)
        cell = np.repeat(np.arange(len(celle)), quanti)
        nuovo = dict(base)
        nuovo["cell"] = torch.from_numpy(cell.astype(np.int64))
        f = F.salva(uscita / f"{nome}.npz", nuovo, celle,
                    istante="layout di partenza",
                    origine=f"ftrun.layout regola={nome} da {Path(stato_f).name}")
        occupati = int((quanti > 0).sum())
        print(f"  {nome:12} {occupati:3} esagoni occupati, massimo {int(quanti.max())} veicoli in uno  -> {f.name}")
        fatti.append(f)
    return fatti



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
    ap.add_argument("--stato", required=True, help="stato_flotta.npz di partenza (formato F)")
    ap.add_argument("--uscita", default=_uscita_predefinita(""))
    ap.add_argument("--modello", default=str(MODELLO))
    a = ap.parse_args(argv)
    print(f"Layout da {a.stato}:")
    costruisci(Path(a.stato), Path(a.uscita), Path(a.modello))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
