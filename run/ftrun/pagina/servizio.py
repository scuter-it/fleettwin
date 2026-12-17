"""Quello che la pagina sa fare, senza la parte HTTP: così si prova con i test, senza aprire una porta.

Ogni metodo torna un dizionario pronto per diventare JSON, oppure solleva `Rifiuto` con il codice HTTP
e una frase che la pagina mostra così com'è.

DUE REGOLE.
- La pagina non passa mai percorsi di file: le Schede di base si scelgono per nome fra quelle date
  all'avvio, i run per nome fra quelli dell'Archivio, le bozze per il numero che il server ha dato.
- Si lancia solo una bozza che il server ha scritto e che una persona ha approvato nella pagina.
"""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path

import yaml

from .. import fatti, linguaggio, orchestratore as orc, rapporto
from ..lancio import Lancio, LancioRifiutato
from ..scheda import SchedaNonValida, leggi

RADICE = Path(__file__).resolve().parent.parent.parent
NOME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$")
QUANTI_ESEMPI = 8
# Il giudizio dell'Orchestratore legge un mese intero. Un modello che ragiona ad alta voce, con i gettoni
# che bastano per una bozza (8000 in motore.esempio.sh), finisce lo spazio prima di scrivere la risposta:
# provato il 17/12 con Nemotron, che con 20000 risponde in un minuto e mezzo. Vale solo per quel giudizio.
GETTONI_LETTURA, SECONDI_LETTURA = 20000, 420


class Rifiuto(Exception):
    def __init__(self, codice: int, messaggio: str):
        super().__init__(messaggio)
        self.codice, self.messaggio = codice, messaggio


def pulito(x):
    """Lo stesso oggetto senza NaN né infiniti (nel JSON del browser non esistono)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): pulito(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [pulito(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):          # numeri di numpy
        return pulito(x.item())
    return x


def _con_il_prima(mosse: list, prima: dict) -> list:
    """Le mosse con il valore di adesso letto dal catalogo: per quelle che muovono più voci insieme (il
    turno) `applica` non lo sa dire, e la pagina mostrerebbe «— → 9-13»."""
    return [{**m, "prima": prima.get(m["mossa"]) if m.get("prima") is None else m["prima"]} for m in mosse]


def _motore_dall_ambiente():
    try:
        return linguaggio.da_ambiente(), ""
    except linguaggio.MotoreNonConfigurato:
        return None, "Nessun motore linguistico configurato: source motore.esempio.sh, poi riavvia la pagina."
    except OSError as e:                              # il file della chiave non c'è
        return None, f"Il file della chiave non si legge ({type(e).__name__}): vedi motore.esempio.sh."


class Servizio:
    def __init__(self, archivio: Path, basi: list, motore="ambiente", modello_citta: str | None = None,
                 cartella_lanci: Path | None = None, domande: Path | None = None):
        self.archivio = Path(archivio).expanduser()
        self.modello_citta = modello_citta
        self.cartella_lanci = Path(cartella_lanci).expanduser() if cartella_lanci else self.archivio.parent / "lanci-pagina"
        self.motore, self.senza_motore = _motore_dall_ambiente() if motore == "ambiente" else (motore, "")
        if self.motore is None and not self.senza_motore:
            self.senza_motore = "Nessun motore linguistico configurato."
        self.basi = {}
        for f in basi:
            f = Path(f).expanduser().resolve()
            voce = {"file": f, "valida": True, "nota": ""}
            try:
                dati = leggi(f, modello_citta).dati
                voce.update(nome=dati["nome"], descrizione=str(dati.get("descrizione") or "").strip(),
                            mese="mese" in dati, giorni=(dati.get("mese") or {}).get("giorni"),
                            versioni=(dati.get("mese") or {}).get("versioni_di_domani"))
            except (SchedaNonValida, OSError, KeyError, yaml.YAMLError) as e:
                voce.update(nome=f.stem, descrizione="", mese=False, giorni=None, versioni=None,
                            valida=False, nota=str(e)[:300])
            self.basi[voce["nome"]] = voce
        self.esempi = self._esempi(domande or RADICE / "esempi" / "domande")
        self.bozze, self.lancio, self._letture = {}, None, {}

    @staticmethod
    def _esempi(cartella: Path) -> list:
        fuori = []
        for f in sorted(Path(cartella).glob("*.yaml")):
            try:
                d = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue                               # un esempio rotto non spegne la pagina
            if d.get("domanda") and d.get("partizione") == "treno":
                fuori.append({"caso": str(d.get("caso", f.stem)), "domanda": str(d["domanda"])})
        return fuori[:QUANTI_ESEMPI]

    # ------------------------------------------------------------------ quello che si legge

    def stato(self) -> dict:
        m = self.motore
        return pulito({
            "motore": None if m is None else {"nome": m.nome, "remoto": bool(getattr(m, "remoto", False))},
            "senza_motore": self.senza_motore,
            "basi": [{k: v[k] for k in ("nome", "descrizione", "mese", "giorni", "versioni", "valida", "nota")}
                     for v in self.basi.values()],
            "esempi": self.esempi, "mosse": len(orc.MOSSE),
            "lancio": self.lancio.stato() if self.lancio else None})

    def mesi(self) -> list:
        return pulito(rapporto.elenco(self.archivio))

    def _cartella(self, run) -> Path:
        if not isinstance(run, str) or not NOME.match(run) or not (self.archivio / run / "mese.json").is_file():
            raise Rifiuto(404, "Questo run non è fra i mesi dell'Archivio.")
        return self.archivio / run

    def rapporto(self, run) -> dict:
        cartella = self._cartella(run)
        try:
            return pulito(rapporto.del_mese(cartella))
        except rapporto.SenzaVerdetto:
            raise Rifiuto(422, f"«{run}» è nell'Archivio ma il Valutatore non è ancora passato.") from None
        except (OSError, ValueError, KeyError) as e:
            raise Rifiuto(422, f"«{run}» non si lascia leggere ({type(e).__name__}): niente rapporto.") from None

    # ------------------------------------------------------------------ dalla domanda alla bozza

    def bozza(self, domanda, base) -> dict:
        voce = self.basi.get(base) if isinstance(base, str) else None
        if voce is None or not voce["valida"]:
            raise Rifiuto(400, "Scegli una delle Schede di base valide.")
        if not isinstance(domanda, str) or len(domanda) > 1000:
            raise Rifiuto(400, "La domanda è un testo di al più 1000 caratteri.")
        domanda = domanda.strip()
        if not domanda:                                # nessuna domanda: la Scheda di base così com'è
            dati = yaml.safe_load(voce["file"].read_text())
            if self.modello_citta:
                dati["mondo"]["modello_citta"] = self.modello_citta
            b = orc.Bozza(dati=dati, nome=dati["nome"], applicate=[], scartate=[], perche="", base=voce["file"])
        elif self.motore is None:
            raise Rifiuto(503, f"{self.senza_motore} Senza motore puoi lanciare la Scheda di base così com'è.")
        else:
            try:
                b = orc.bozza(domanda, voce["file"], self.motore, self.modello_citta)
                b.applicate = _con_il_prima(b.applicate, orc.valori_di_adesso(yaml.safe_load(voce["file"].read_text())))
            except orc.DatoRiservato as e:
                raise Rifiuto(400, f"Fermata prima di spedire: {e}") from None
            except linguaggio.RispostaNonValida as e:
                raise Rifiuto(502, f"Il modello non ha risposto con il blocco JSON concordato: {str(e)[:300]}") from None
            except (SchedaNonValida, orc.MossaNonValida) as e:
                raise Rifiuto(422, f"La bozza che ne esce non è una Scheda valida: {str(e)[:300]}") from None
            except Exception as e:                     # rete, chiave, tempo scaduto
                raise Rifiuto(502, f"Il motore linguistico non ha risposto ({type(e).__name__}).") from None
        numero = str(len(self.bozze) + 1)
        self.bozze[numero] = b
        mese = b.dati.get("mese") or {}
        return pulito({
            "id": numero, "nome": b.nome, "domanda": domanda, "base": voce["nome"],
            "applicate": b.applicate, "scartate": b.scartate, "perche": b.perche,
            "yaml": yaml.safe_dump(b.dati, sort_keys=False, allow_unicode=True),
            "mese": bool(mese), "giorni": mese.get("giorni"), "versioni": mese.get("versioni_di_domani"),
            "in_archivio": (self.archivio / b.nome).exists(),
            "ha_verdetto": (self.archivio / b.nome / "verdetto.json").is_file()})

    # ------------------------------------------------------------------ il lancio

    def lancia(self, numero, approvata) -> dict:
        b = self.bozze.get(numero) if isinstance(numero, str) else None
        if b is None:
            raise Rifiuto(404, "Questa bozza non c'è più: rifai la domanda.")
        if approvata is not True:
            raise Rifiuto(400, "La bozza la approva una persona: metti il segno di spunta prima di lanciare.")
        if self.lancio is not None and self.lancio.esito == "gira":
            raise Rifiuto(409, f"Sta già girando «{self.lancio.nome}»: la GPU è una, aspetta che finisca.")
        try:
            self.lancio = Lancio(b.dati, self.archivio, self.cartella_lanci)
        except (LancioRifiutato, SchedaNonValida) as e:
            raise Rifiuto(409, str(e)[:400]) from None
        return self.lancio.stato()

    def stato_lancio(self) -> dict:
        return {"lancio": self.lancio.stato() if self.lancio else None}

    # ------------------------------------------------------------------ le domande sul risultato

    def chiedi(self, run, impronta, domanda) -> dict:
        cartella = self._cartella(run)
        r = self.rapporto(run)
        if impronta != r["impronta"]:
            raise Rifiuto(409, "Il verdetto è cambiato da quando hai aperto la pagina: ricarica il run.")
        try:
            return pulito(fatti.rispondi(r, domanda, self.motore,
                                         lambda s, h, g: rapporto.incrocio(cartella, s, h, g)))
        except fatti.DomandaNonValida as e:
            raise Rifiuto(400, str(e)) from None

    def lettura(self, run, impronta) -> dict:
        """Il giudizio dell'Orchestratore: il verdetto risponde alla domanda? e le mosse per il prossimo run."""
        cartella = self._cartella(run)
        r = self.rapporto(run)
        if impronta != r["impronta"]:
            raise Rifiuto(409, "Il verdetto è cambiato da quando hai aperto la pagina: ricarica il run.")
        if self.motore is None:
            raise Rifiuto(503, f"{self.senza_motore} Questo giudizio lo dà il modello: senza, non c'è.")
        if (run, impronta) not in self._letture:
            motore = copy.copy(self.motore)             # più spazio per pensare, solo qui
            if hasattr(motore, "gettoni"):
                motore.gettoni = max(motore.gettoni, GETTONI_LETTURA)
                motore.secondi = max(motore.secondi, SECONDI_LETTURA)
            try:
                lt = orc.lettura(cartella, motore)
                orc.scrivi_lettura(lt, cartella, self.motore)
            except orc.DatoRiservato as e:
                raise Rifiuto(400, f"Fermata prima di spedire: {e}") from None
            except linguaggio.RispostaNonValida as e:
                raise Rifiuto(502, f"Il modello non ha risposto con il blocco JSON concordato: {str(e)[:300]}") from None
            except Exception as e:
                raise Rifiuto(502, f"Il motore linguistico non ha risposto ({type(e).__name__}).") from None
            self._letture[(run, impronta)] = {
                "risposta": lt.risposta, "proposte": _con_il_prima(lt.proposte, r["manopole"]),
                "scartate": lt.scartate, "perche": lt.perche,
                "domanda": lt.sintesi.get("domanda di partenza"), "motore": self.motore.nome}
        return pulito(self._letture[(run, impronta)])
