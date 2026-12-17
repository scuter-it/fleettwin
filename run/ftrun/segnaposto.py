"""Genera i riferimenti segnaposto da quelli veri, tenendo le chiavi e buttando i valori.

Perche' esiste. `riferimenti/` porta dato di business — corse reali, quota servita, il
contratto con l'operatore, il listino — e non esce dal portatile.
Ma `ftrun/valutatore.py`, `layout.py` e `ricerca_layout.py` cercano quel file e senza non
partono. Il segnaposto ha le STESSE CHIAVI e valori inventati: il codice gira, i verdetti non
vogliono dire niente, e si vede a occhio che non vogliono dire niente. E' quello che rende
`ftrun/` pubblicabile.

    python -m ftrun.segnaposto            # rigenera riferimenti/segnaposto/ da riferimenti/

Due cose imparate facendolo, scritte qui perche' non si ripetano:

1. LE SENTINELLE NON SI TOCCANO. `costi.soglia_token_compresi` puo' valere la parola
   `capacita_turni`, che dice al codice "la soglia calcolala dai turni". Sostituendola con
   un testo qualunque la sentinella non combacia piu', il ramo non viene preso e la stringa
   finisce dentro una sottrazione (`valutatore_mese.py:383`). Qui si tengono le stringhe che
   sembrano identificatori — minuscole, cifre e trattini bassi, corte — e si butta la prosa.
   Sono quattro in tutto: capacita_turni, zone_bonus, service, observed.

2. GLI ESAGONI NON SONO DI MILANO. I due csv hanno celle H3 vere, cosi' il formato regge,
   ma prese intorno al centro segnaposto (45.0, 9.0) e non intorno al Duomo: dove l'operatore
   trova rimozioni e dove stanno le zone bonus e' informazione operativa.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import yaml

VERI = Path(__file__).resolve().parents[1] / "riferimenti"
SEGNAPOSTO = VERI / "segnaposto"
CENTRO = (45.0, 9.0)  # non Milano, apposta

_SENTINELLA = re.compile(r"[a-z][a-z0-9_]*")


_H3 = re.compile(r"^8[0-9a-f]{14}$")


def pare_sentinella(s: str) -> bool:
    """Vero per un identificatore che il codice confronta, falso per una frase."""
    return bool(_SENTINELLA.fullmatch(s)) and len(s) <= 24


def falso(chiave: str, v):
    k = str(chiave).lower()
    if isinstance(v, bool):
        return v                                    # i booleani sono scelte, non misure
    if isinstance(v, str):
        return v if pare_sentinella(v) else "SEGNAPOSTO"
    if isinstance(v, (int, float)):
        if "quota" in k or "probabilita" in k:
            return 0.5
        if "tolleranza" in k or "scarto" in k:
            return 0.5
        if "permille" in k:
            return 10.0
        if "lat" in k:
            return CENTRO[0]
        if "lng" in k:
            return CENTRO[1]
        return 1 if isinstance(v, int) else 1.0
    return v


def svuota(d, chiave: str = ""):
    if isinstance(d, dict):
        # Anche le CHIAVI possono essere dato vero: un elenco «esagono -> conteggio» porta gli esagoni nelle
        # chiavi. Una chiave che e' un indice H3 diventa una cella segnaposto, come nei due csv.
        celle = iter(celle_segnaposto())
        return {(next(celle) if isinstance(k, str) and _H3.match(k) else k): svuota(v, k) for k, v in d.items()}
    if isinstance(d, list):
        return [svuota(v, chiave) for v in d]
    return falso(chiave, d)


TESTA_MILANO = """# RIFERIMENTI SEGNAPOSTO — nessuno di questi numeri e' vero.
#
# Generato da `python -m ftrun.segnaposto`: stesse chiavi di `riferimenti/milano.yaml`,
# valori inventati. Il file vero porta dato di business e non esce dal portatile.
#
# Serve a far girare il Valutatore, il Layout e la Ricerca layout senza il file vero — su
# numeri che non vogliono dire niente, ed e' giusto cosi'. Per usare quello vero:
#   FTRUN_RIFERIMENTI=riferimenti/milano.yaml python -m ftrun.valutatore_mese <mese>
"""

TESTA_ECONOMIA = """# ECONOMIA SEGNAPOSTO — nessuno di questi importi e' vero.
#
# Generato da `python -m ftrun.segnaposto`. Gli importi veri sono il contratto con
# l'operatore e il listino: stanno solo in `riferimenti/economia.yaml`.
#
# E' il motivo per cui questo file esiste: `ftrun/offusca.py` e' un cambio di unita'
# LINEARE. Un solo importo vero scritto da qualche parte — un commento, un README, il
# racconto di una prova — basta a ricavare il cambio e a riportare in euro tutto il resto.
# Per questo qui dentro non ce n'e' nessuno, nemmeno come esempio.
"""


def celle_segnaposto(quante_corone: int = 4) -> list[str]:
    """Celle H3 vere ma lontane da Milano, cosi' il formato regge e la geografia no."""
    import h3

    return sorted(h3.grid_disk(h3.latlng_to_cell(*CENTRO, 8), quante_corone))


def genera(veri: Path = VERI, uscita: Path = SEGNAPOSTO) -> list[Path]:
    uscita.mkdir(parents=True, exist_ok=True)
    fatti = []

    mil = svuota(yaml.safe_load((veri / "milano.yaml").read_text()))
    mil["citta"] = "CITTA SEGNAPOSTO"
    mil["formato"] = yaml.safe_load((veri / "milano.yaml").read_text())["formato"]
    f = uscita / "milano.yaml"
    f.write_text(TESTA_MILANO + yaml.safe_dump(mil, allow_unicode=True, sort_keys=False))
    fatti.append(f)

    eco = svuota(yaml.safe_load((veri / "economia.yaml").read_text()))
    f = uscita / "economia.yaml"
    f.write_text(TESTA_ECONOMIA + yaml.safe_dump(eco, allow_unicode=True, sort_keys=False))
    fatti.append(f)

    celle = celle_segnaposto()
    intestazione = (veri / "rimozioni_per_esagono.csv").read_text().splitlines()[0].split(",")
    f = uscita / "rimozioni_per_esagono.csv"
    with f.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(intestazione)
        for c in celle:
            w.writerow([c] + [falso(k, 1.0) for k in intestazione[1:]])
    fatti.append(f)

    f = uscita / "zone.csv"
    with f.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["h3", "zona"])
        for i, c in enumerate(celle):
            w.writerow([c, ["centro", "zone_bonus", "periferia"][i % 3]])
    fatti.append(f)
    return fatti


def main(argv=None) -> int:
    for f in genera():
        print(f"  {f.relative_to(Path.cwd()) if f.is_relative_to(Path.cwd()) else f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
