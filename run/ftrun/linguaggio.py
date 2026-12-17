"""Il motore linguistico: l'unico punto del progetto che parla con un LLM.

PERCHÉ STA DA SOLO. Quale LLM usare è una decisione aperta (Nemotron nel cloud NVIDIA, oppure un
modello in casa su una GPU nostra). Tenere la chiamata in un file solo vuol dire che la decisione
si prende cambiando due variabili d'ambiente, non riscrivendo l'Orchestratore. E vuol dire che i
test girano senza rete e senza chiave: il `MotoreFinto` risponde quello che gli abbiamo messo in
bocca, quindi la catena resta verde su un portatile staccato.

LE TRE REGOLE DI QUESTO FILE.
1. **Si chiede sempre JSON.** La risposta del modello non è prosa da interpretare: è un blocco di
   dati che l'Orchestratore controlla voce per voce. Se non è JSON, è un errore, non un'opinione.
2. **Temperatura 0.** Stessa domanda, stessa risposta: un run dev'essere rifacibile.
3. **Niente dipendenze nuove.** Si usa `urllib` della libreria standard, non `openai` né
   `requests`: l'hackathon gira con quello che c'è, e l'API è compatibile OpenAI sia su
   build.nvidia.com sia davanti a un `vllm`/`llama.cpp` in casa.

LA DIFFERENZA FRA «REMOTO» E «IN CASA». `Motore.remoto` è vero quando i byte escono da questa
macchina. L'Orchestratore lo guarda per decidere cosa ha il permesso di spedire: con un motore
remoto l'economia vera non parte (vedi `ftrun/orchestratore.py`, la guardia). `localhost` e
`127.0.0.1` non sono remoti.

Configurazione (niente chiavi scritte nel repository):

    export FTRUN_LLM_URL=https://integrate.api.nvidia.com/v1     # oppure http://localhost:8000/v1
    export FTRUN_LLM_MODELLO=nvidia/<modello>                    # l'id esatto sta nel catalogo del servizio
    export FTRUN_LLM_CHIAVE=nvapi-…                              # oppure FTRUN_LLM_CHIAVE_FILE=~/.nvidia_api_key
    export FTRUN_LLM_GETTONI=6000                                # solo per i modelli che ragionano a lungo
    export FTRUN_LLM_SECONDI=300                                 # idem: pensare a lungo richiede tempo
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

SECONDI = 90                      # un modello grande ci mette qualche decina di secondi
GETTONI_MASSIMI = 2000            # la risposta è un blocco JSON corto, non un tema
IN_CASA = ("localhost", "127.0.0.1", "::1", "")


class MotoreNonConfigurato(RuntimeError):
    """Manca l'indirizzo o il modello: si dice come si configura, non si indovina."""


class RispostaNonValida(ValueError):
    """Il modello ha risposto qualcosa che non è il blocco JSON chiesto."""


def _blocchi_bilanciati(testo: str):
    """Tutti i blocchi {...} bilanciati del testo, nell'ordine in cui compaiono."""
    livello = 0
    apertura = -1
    for i, c in enumerate(testo):
        if c == "{":
            if livello == 0:
                apertura = i
            livello += 1
        elif c == "}" and livello:
            livello -= 1
            if livello == 0:
                yield testo[apertura:i + 1]


SEGNAPOSTO = re.compile(r"<[a-zA-Zàèéìòù_ |]{2,40}>")


def _e_un_facsimile_rotto(frammento: str) -> bool:
    """Vero se il frammento è lo schema vuoto: non si parsifica perché `<valore>` non è JSON."""
    return bool(SEGNAPOSTO.search(frammento))


def _e_un_facsimile(d: dict) -> bool:
    """Vero se il blocco è il modello vuoto del formato, non una risposta.

    I modelli che ragionano ad alta voce ricopiano prima lo schema che gli abbiamo dato
    — `{"mossa": "<nome>", "valore": <valore>}` — e scrivono la risposta vera più sotto.
    Un fac-simile si riconosce dai segnaposto fra parentesi angolate.
    """
    def segnaposto(x) -> bool:
        if isinstance(x, str):
            s = x.strip()
            return s.startswith("<") and s.endswith(">")
        if isinstance(x, dict):
            return any(segnaposto(v) for v in x.values())
        if isinstance(x, list):
            return any(segnaposto(v) for v in x)
        return False
    return segnaposto(d)


def _json_dal_testo(testo: str) -> dict:
    """Il blocco di dati che il modello ha davvero scritto.

    Non è sempre il primo che si incontra. Chi ragiona ad alta voce ricopia lo schema, poi prova
    una strada, poi si corregge: l'ultimo blocco valido è la sua risposta, i precedenti sono il
    suo pensiero. Quindi si guardano tutti, si buttano i fac-simile, e si tiene l'ultimo.
    """
    if not isinstance(testo, str):
        # Capita davvero: un servizio che torna «content: null» faceva cadere l'esame intero con un
        # errore di tipo, invece di dare zero a un caso solo e tirare avanti.
        raise RispostaNonValida(f"la risposta non è testo ma {type(testo).__name__}: {testo!r}")
    try:
        d = json.loads(testo)
        if isinstance(d, dict):
            return d
    except json.JSONDecodeError:
        pass

    buoni, facsimili, rotti = [], [], []
    for frammento in _blocchi_bilanciati(testo):
        try:
            d = json.loads(frammento)
        except json.JSONDecodeError as e:
            (facsimili if _e_un_facsimile_rotto(frammento) else rotti).append(
                frammento if _e_un_facsimile_rotto(frammento) else f"{e}: {frammento[:120]}")
            continue
        if not isinstance(d, dict):
            continue
        (facsimili if _e_un_facsimile(d) else buoni).append(d)

    if buoni:
        return buoni[-1]
    if facsimili:
        ultimo = facsimili[-1]
        if isinstance(ultimo, dict):
            ultimo = json.dumps(ultimo, ensure_ascii=False)
        raise RispostaNonValida(
            "il modello ha ricopiato lo schema invece di compilarlo, e non ha scritto nessun "
            f"blocco vero: {str(ultimo)[:200]}")
    if rotti:
        raise RispostaNonValida("blocco JSON rotto: " + rotti[-1][:300])
    raise RispostaNonValida(f"nessun blocco JSON nella risposta: {testo[:200]!r}")


class Motore:
    """Interfaccia: dato un ruolo e una domanda, torna un blocco di dati."""

    nome = "motore"
    remoto = False

    def chiedi(self, sistema: str, utente: str) -> dict:         # pragma: no cover - interfaccia
        """Un blocco di dati: è così che parla l'Orchestratore."""
        raise NotImplementedError

    def chiedi_testo(self, sistema: str, utente: str) -> str:    # pragma: no cover - interfaccia
        """Testo libero. Serve a chi riflette su un prompt: lì la risposta è prosa, non dati."""
        raise NotImplementedError


class MotoreFinto(Motore):
    """Risponde quello che gli si mette in bocca. Serve ai test e alle prove a secco.

    Tiene anche l'elenco di tutto quello che gli è stato chiesto (`chieste`): è così che il test
    della riservatezza controlla che gli importi non siano mai finiti dentro la domanda.
    """

    nome = "finto"
    remoto = False

    def __init__(self, risposte):
        self.risposte = [risposte] if isinstance(risposte, dict) else list(risposte)
        self.chieste: list[tuple[str, str]] = []

    def chiedi(self, sistema: str, utente: str) -> dict:
        self.chieste.append((sistema, utente))
        if not self.risposte:
            raise RispostaNonValida("il motore finto ha finito le risposte preparate")
        r = self.risposte.pop(0)
        if isinstance(r, Exception):
            raise r
        return _json_dal_testo(r) if isinstance(r, str) else r

    def chiedi_testo(self, sistema: str, utente: str) -> str:
        self.chieste.append((sistema, utente))
        if not self.risposte:
            raise RispostaNonValida("il motore finto ha finito le risposte preparate")
        r = self.risposte.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)


class MotoreHTTP(Motore):
    """Un servizio compatibile OpenAI: Nemotron su build.nvidia.com, oppure vllm/llama.cpp in casa."""

    def __init__(self, url: str, modello: str, chiave: str | None = None,
                 secondi: int = SECONDI, gettoni: int = GETTONI_MASSIMI):
        self.url = url.rstrip("/")
        self.modello = modello
        self.chiave = chiave
        self.secondi = secondi
        self.gettoni = gettoni
        ospite = urlparse(self.url).hostname or ""
        self.remoto = ospite not in IN_CASA
        self.nome = f"{modello} @ {ospite or self.url}"

    def _corpo(self, sistema: str, utente: str, blocco: bool = True) -> bytes:
        corpo = {
            "model": self.modello,
            "messages": [{"role": "system", "content": sistema},
                         {"role": "user", "content": utente}],
            "temperature": 0,                       # stessa domanda, stessa risposta
            "top_p": 1,
            "max_tokens": self.gettoni,
            "stream": False,
        }
        if blocco:
            # Chi riflette scrive prosa: chiedergli un blocco di dati lo farebbe rispondere male,
            # o lo farebbe rifiutare dal servizio.
            corpo["response_format"] = {"type": "json_object"}
        return json.dumps(corpo).encode()

    def chiedi(self, sistema: str, utente: str) -> dict:
        return _json_dal_testo(self.chiedi_testo(sistema, utente, blocco=True))

    def chiedi_testo(self, sistema: str, utente: str, blocco: bool = False) -> str:
        testate = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.chiave:
            testate["Authorization"] = f"Bearer {self.chiave}"
        richiesta = urllib.request.Request(f"{self.url}/chat/completions",
                                           data=self._corpo(sistema, utente, blocco),
                                           headers=testate, method="POST")
        try:
            with urllib.request.urlopen(richiesta, timeout=self.secondi) as risposta:
                fuori = json.loads(risposta.read().decode())
        except urllib.error.HTTPError as e:
            dettaglio = e.read().decode(errors="replace")[:400]
            raise RispostaNonValida(f"{self.nome}: HTTP {e.code}\n{dettaglio}") from e
        except urllib.error.URLError as e:
            raise RispostaNonValida(f"{self.nome}: non risponde ({e.reason})") from e
        except TimeoutError as e:
            # Il tempo scaduto mentre si legge la risposta NON passa da URLError: arriva nudo e
            # faceva cadere l'esame intero. Un modello che ragiona a lungo e' lento, non e' un
            # errore: si segna zero a questo caso, si dice quanto si e' aspettato, si tira avanti.
            raise RispostaNonValida(
                f"{self.nome}: non ha risposto entro {self.secondi} s "
                f"(FTRUN_LLM_SECONDI li alza: i modelli che ragionano sono lenti)") from e
        try:
            scelta = fuori["choices"][0]
            messaggio = scelta["message"]
        except (KeyError, IndexError) as e:
            raise RispostaNonValida(f"{self.nome}: risposta di forma inattesa: {str(fuori)[:300]}") from e
        testo = messaggio.get("content")
        if not isinstance(testo, str) or not testo.strip():
            # I modelli che ragionano ad alta voce lasciano «content» vuoto e mettono tutto nel
            # ragionamento. Il blocco di dati, se l'hanno scritto, sta in mezzo a quel discorso: lo
            # andiamo a pescare di là invece di dare per persa la risposta.
            testo = messaggio.get("reasoning_content")
        if not isinstance(testo, str) or not testo.strip():
            motivo = scelta.get("finish_reason")
            if motivo == "length":
                dettaglio = ("si è fermato per lunghezza: il ragionamento ha consumato tutti i "
                             f"gettoni concessi ({self.gettoni}) prima di arrivare alla risposta")
            else:
                dettaglio = f"motivo di fine: {motivo!r}"
            raise RispostaNonValida(f"{self.nome}: risposta vuota, {dettaglio}")
        return testo


def _chiave() -> str | None:
    f = os.environ.get("FTRUN_LLM_CHIAVE_FILE")
    if f:
        return Path(f).expanduser().read_text().strip()
    return os.environ.get("FTRUN_LLM_CHIAVE") or None


def da_ambiente(url: str | None = None, modello: str | None = None) -> Motore:
    """Il motore descritto dalle variabili d'ambiente (o dagli argomenti, che hanno la precedenza)."""
    url = url or os.environ.get("FTRUN_LLM_URL")
    modello = modello or os.environ.get("FTRUN_LLM_MODELLO")
    if not url or not modello:
        raise MotoreNonConfigurato(
            "manca il motore linguistico. Per un servizio compatibile OpenAI:\n"
            "  export FTRUN_LLM_URL=https://integrate.api.nvidia.com/v1   # o http://localhost:8000/v1\n"
            "  export FTRUN_LLM_MODELLO=<id del modello nel catalogo del servizio>\n"
            "  export FTRUN_LLM_CHIAVE=<chiave>    # non serve per un modello in casa\n"
            "Senza motore la Scheda si compila a mano, come si è sempre fatto.")
    # Un modello che ragiona ad alta voce spende gettoni per pensare prima di rispondere, e con il
    # tetto di casa si ferma a meta' ragionamento: FTRUN_LLM_GETTONI lo alza senza toccare il codice.
    gettoni = int(os.environ.get("FTRUN_LLM_GETTONI") or GETTONI_MASSIMI)
    secondi = int(os.environ.get("FTRUN_LLM_SECONDI") or SECONDI)
    return MotoreHTTP(url, modello, _chiave(), secondi=secondi, gettoni=gettoni)
