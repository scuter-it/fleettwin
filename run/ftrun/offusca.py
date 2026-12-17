"""Converte l'economia in unità di lavoro, per quello che sale su Leonardo.

`riferimenti/economia.yaml` e `riferimenti/rimozioni_per_esagono.csv` sono dati interni: quanto incassa
davvero la flotta, quanto paghiamo il partner, in quali esagoni ci rimuovono i veicoli. L'hackathon gira
su macchine condivise, e `leonardo/lancia.sh` copia tutto il repository: in chiaro quei due file
arriverebbero su un filesystem che non è nostro.

COSA FA. Riscrive i soli numeri che il Valutatore usa, divisi per il prezzo di un token: resta un conto
in TOKEN, cioè nell'unità di lavoro del contratto. Non è un travestimento, è il cambio di unità già
deciso il 10/12 come il modo giusto di misurare il lavoro.

PERCHÉ IL VERDETTO NON CAMBIA. Il conto è lineare in ogni importo — ricavo meno lavoro meno rimozioni —
e le due domande che pone sono «il segno si rovescia?» e «il lavoro sfonda il tetto?»: una è un confronto
fra due margini, l'altra fra un costo e un tetto. Dividere tutto per la stessa costante non tocca né
l'una né l'altra. Il test `test_offusca.py` lo verifica sul mese di prova, controllo per controllo.

COSA NON SALE. Il mese per mese del 2026, gli incassi, le query del datalake, il margine operativo, i
conteggi di rimozioni e multe per esagono: niente di tutto questo serve al Valutatore, e quindi niente di
tutto questo viene scritto. Degli esagoni resta l'indice H3 e un tasso in token.

Uso:  python -m ftrun.offusca <cartella_destinazione> [--riferimenti riferimenti]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import yaml

RIFERIMENTI = Path(__file__).resolve().parents[1] / "riferimenti"
# Le chiavi che il quinto controllo del Valutatore legge davvero. Tutto il resto del file non parte.
CHIAVI = ("ricavo_per_corsa", "lavoro_mese", "tetto_massimo_mese", "scarto_di_sicurezza",
          "costo_token", "token_per_intervento", "token_per_turno", "soglia_token_compresi")


def in_token(eco: dict, tariffe: dict) -> tuple[dict, dict]:
    """Da (economia in euro, euro per veicolo-giorno per esagono) a (economia in token, token per esagono)."""
    if str(eco.get("unita", "euro")) != "euro":
        raise ValueError(f"questa economia è già in «{eco.get('unita')}»: si offusca solo quella in euro")
    per_token = float(eco["costi"]["COSTO_TOKEN_EUR"])
    if per_token <= 0:
        raise ValueError("costi.COSTO_TOKEN_EUR dev'essere positivo: è il cambio fra euro e token")
    tk = eco["token_come_unita_di_lavoro"]
    fuori = {
        "unita": "token",
        "cambio": "non in questo file, ed è il punto: senza il prezzo di un token da qui non si torna agli euro",
        "da": "generato da `python -m ftrun.offusca`; l'originale in euro resta sul portatile",
        "ricavo_per_corsa": round(float(eco["ricavi"]["giugno_2026"]["RICAVO_NETTO_PER_CORSA_EUR"]) / per_token, 6),
        "lavoro_mese": round(float(eco["costi"]["operatore_mese_eur"]) / per_token, 6),
        "tetto_massimo_mese": round(float(eco["costi"]["TETTO_MASSIMO_MESE_EUR"]) / per_token, 6),
        "scarto_di_sicurezza": round(float(eco["costi"].get("SCARTO_DI_SICUREZZA_EUR", 0)) / per_token, 6),
        "costo_token": 1.0,                       # un token costa un token: è l'unità di questo file
        "token_per_intervento": float(tk["token_per_intervento"]),
        "token_per_turno": float(tk["token_per_turno"]),
        "soglia_token_compresi": eco["costi"].get("soglia_token_compresi", "capacita_turni"),
    }
    return fuori, {h3: round(v / per_token, 8) for h3, v in tariffe.items()}


def leggi(riferimenti: Path) -> tuple[dict, dict]:
    eco = yaml.safe_load((riferimenti / "economia.yaml").read_text())
    with (riferimenti / "rimozioni_per_esagono.csv").open() as fh:
        tariffe = {r["h3"]: float(r["eur_attesi_per_veicolo_giorno"]) for r in csv.DictReader(fh)}
    return eco, tariffe


def scrivi(dove: Path, fuori: dict, tariffe: dict) -> tuple[Path, Path]:
    dove.mkdir(parents=True, exist_ok=True)
    f_eco, f_rim = dove / "economia.yaml", dove / "rimozioni_per_esagono.csv"
    f_eco.write_text("# ECONOMIA IN TOKEN — generato da `python -m ftrun.offusca`, NON si modifica a mano.\n"
                     "# Un token è l'unità di lavoro del contratto con l'operatore.\n"
                     "# Gli euro non sono qui, e nemmeno il cambio: questo file non torna indietro.\n\n"
                     + yaml.safe_dump(fuori, sort_keys=False, allow_unicode=True))
    with f_rim.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["h3", "attesi_per_veicolo_giorno"])
        for h3, v in tariffe.items():
            w.writerow([h3, v])
    return f_eco, f_rim


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Scrive l'economia in token per il cluster.")
    p.add_argument("destinazione", type=Path)
    p.add_argument("--riferimenti", type=Path, default=RIFERIMENTI)
    a = p.parse_args(argv)
    eco, tariffe = leggi(a.riferimenti.expanduser())
    f_eco, f_rim = scrivi(a.destinazione.expanduser(), *in_token(eco, tariffe))
    print(f"economia in token: {f_eco}\nrimozioni in token ({len(tariffe)} esagoni): {f_rim}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
