"""Il lancio di un mese dalla pagina: simulazione, poi Valutatore, uno alla volta.

La pagina (`ftrun.pagina`) non simula: dopo che una persona ha approvato la bozza, chiama questo file,
che fa partire in fila gli stessi due comandi che si lanciano a mano,

    python -m ftrun.mese <scheda> --archivio <archivio>
    python -m ftrun.valutatore_mese <archivio>/<nome>

ognuno in un processo suo, così la memoria della GPU torna libera quando finisce. Quello che stampano
va in un file di log accanto alla Scheda approvata.

QUANTO MANCA. `ftrun.mese` non stampa niente mentre gira, ma salva lo stato di ogni giorno: i giorni
fatti si contano dai file in `stati/`.

UNO ALLA VOLTA. La GPU è una: mentre un mese gira, un secondo lancio viene rifiutato. Se il nome c'è
già nell'Archivio non si sovrascrive niente: si dice che c'è già, e la pagina apre quello.

DOVE GIRA. Su questa macchina. Su un cluster il mese si lancia dallo script di coda: i risultati
tornano nell'Archivio e la pagina li legge come gli altri.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

from .scheda import leggi

RADICE = Path(__file__).resolve().parent.parent
PASSI = ("simulazione", "valutatore")
CODA_DEL_LOG = 1500            # caratteri del log che si mostrano quando un passo fallisce


class LancioRifiutato(RuntimeError):
    """Il lancio non parte, e il messaggio dice perché."""


class Lancio:
    """Un mese che gira (o che ha finito): lo stato lo si legge con `stato()`."""

    def __init__(self, dati: dict, archivio: Path, cartella_lanci: Path, comando=None):
        self.nome = str(dati.get("nome") or "")
        if not self.nome or "mese" not in dati:
            raise LancioRifiutato("La pagina lancia solo mesi: questa Scheda non ha il blocco «mese».")
        self.archivio = Path(archivio).expanduser()
        self.cartella = self.archivio / self.nome
        if self.cartella.exists():
            raise LancioRifiutato(f"«{self.nome}» c'è già nell'Archivio: non si sovrascrive.")
        self.giorni = int(dati["mese"]["giorni"])
        cartella_lanci = Path(cartella_lanci).expanduser()
        cartella_lanci.mkdir(parents=True, exist_ok=True)
        self.scheda = cartella_lanci / f"{self.nome}.yaml"
        self.scheda.write_text("# Approvata dalla pagina e lanciata da ftrun.lancio.\n"
                               + yaml.safe_dump(dati, sort_keys=False, allow_unicode=True))
        leggi(self.scheda)                 # non valida: salta qui, prima di partire
        self.log = cartella_lanci / f"{self.nome}.log"
        self.comando = comando or (lambda passo: {
            "simulazione": [sys.executable, "-m", "ftrun.mese", str(self.scheda), "--archivio", str(self.archivio)],
            "valutatore": [sys.executable, "-m", "ftrun.valutatore_mese", str(self.cartella)]}[passo])
        self.passo, self.esito, self.errore = PASSI[0], "gira", ""
        self.inizio, self.fine = time.time(), None
        self._filo = threading.Thread(target=self._gira, daemon=True)
        self._filo.start()

    def _gira(self) -> None:
        with open(self.log, "w") as log:
            for passo in PASSI:
                self.passo = passo
                log.write(f"== {passo}\n")
                log.flush()
                try:
                    codice = subprocess.run(self.comando(passo), cwd=RADICE, stdout=log, stderr=subprocess.STDOUT,
                                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}).returncode
                except OSError as e:
                    codice, self.errore = 1, str(e)
                if codice != 0:
                    log.flush()
                    self.esito = "fallito"
                    self.errore = self.errore or self.log.read_text(errors="replace")[-CODA_DEL_LOG:]
                    self.fine = time.time()
                    return
        self.esito, self.fine = "finito", time.time()

    def aspetta(self, secondi: float | None = None) -> None:
        self._filo.join(secondi)

    def giorni_fatti(self) -> int:
        return len(list((self.cartella / "stati").glob("giorno_*_gemello.npz")))

    def stato(self) -> dict:
        return {"run": self.nome, "esito": self.esito, "passo": self.passo, "passi": list(PASSI),
                "giorni": self.giorni, "giorni_fatti": min(self.giorni, self.giorni_fatti()),
                "secondi": round((self.fine or time.time()) - self.inizio), "errore": self.errore}
