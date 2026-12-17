"""Script del job: Scheda di run → Generatore → Simulatore → Archivio.

Uso:
  python -m ftrun.job esempi/scheda_prova.yaml [--archivio CARTELLA] [--sovrascrivi]

Oggi (v0) usa la catena esistente: il Generatore è un file già prodotto da city-mapper
e il Simulatore è FleetTwin. Non contiene nessun LLM. Il Valutatore gira a parte.
"""

from __future__ import annotations

import argparse
import sys

from . import adattatore, archivio
from .scheda import SchedaNonValida, leggi


def esegui(percorso_scheda, cartella_archivio=None, sovrascrivi=False, stampa=print, modello_citta=None):
    scheda = leggi(percorso_scheda, modello_citta=modello_citta)
    stampa(f"Scheda {scheda.nome}: valida" + (f", {len(scheda.avvisi)} avvisi" if scheda.avvisi else ""))
    for a in scheda.avvisi:
        stampa(f"  avviso: {a}")
    esito = adattatore.simula(scheda)
    w = esito.world
    stampa(f"Simulato: {len(esito.candidati)} candidati × {len(esito.giornate)} giornate, "
           f"{w.n_cells} esagoni, {w.n_vehicles} veicoli, {w.n_steps} passi, "
           f"{scheda['esecuzione']['motore']} su {scheda['esecuzione']['dispositivo']}: {esito.secondi:.2f} s")
    cartella = archivio.scrivi(scheda, esito, cartella_archivio, sovrascrivi)
    stampa(f"Archivio: {cartella}")
    return cartella


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scheda")
    ap.add_argument("--archivio", help=f"cartella dell'Archivio (predefinita: {archivio.ARCHIVIO_PREDEFINITO})")
    ap.add_argument("--sovrascrivi", action="store_true", help="sovrascrive un run con lo stesso nome")
    ap.add_argument("--modello-citta", help="cartella del Modello città al posto di quella nella Scheda "
                                           "(sul cluster i file stanno altrove); finisce in run.json")
    args = ap.parse_args(argv)
    try:
        esegui(args.scheda, args.archivio, args.sovrascrivi, modello_citta=args.modello_citta)
    except SchedaNonValida as e:
        print(e, file=sys.stderr)
        return 1
    except (FileExistsError, NotImplementedError) as e:
        print(f"errore: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
