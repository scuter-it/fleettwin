"""L'Orchestratore: dalla domanda a parole alla Scheda, e dal verdetto al racconto.

A COSA SERVE. Oggi la Scheda di run (formato C) la compila una persona, voce per voce, e i
risultati li legge il Valutatore in un verdetto giusto ma fitto. L'Orchestratore è il pezzo che
chiude il giro: il manager di flotta chiede «e se di notte spostassimo di più?», esce una **bozza**
di Scheda valida; finito il run, legge l'Archivio e il verdetto e racconta cosa è successo
proponendo il prossimo run. Il giro è: domanda → Scheda → job → Archivio → Valutatore → racconto →
domanda nuova.

LE DUE REGOLE CHE LO RENDONO INNOCUO.

1. **L'LLM sceglie quale manopola girare, non il numero che esce.** Non scrive YAML a mano libera:
   sceglie fra le MOSSE dichiarate qui sotto, ognuna con la sua voce reale della Scheda e il suo
   dominio. Una mossa che non esiste, o un valore fuori dominio, viene scartata e scritta nel
   rapporto: non arriva mai nel file. Poi la bozza passa comunque da `ftrun.scheda.leggi`, lo
   stesso controllo di sempre. Nessun numero di un risultato viene mai da un modello linguistico:
   quelli li fanno il Simulatore e il Valutatore, che sono codice fisso.
2. **Si parte da una Scheda già approvata.** L'Orchestratore non inventa un run da zero: prende una
   Scheda che gira e muove le voci che la domanda tocca. Tutto il resto resta identico, quindi i
   due run sono confrontabili — che è l'unica cosa che il manager di flotta vuole davvero.

E resta la regola del formato C: la bozza **la approva una persona**. Il file esce con
`# BOZZA — da approvare` in testa.

RISERVATEZZA. Con un motore remoto (il cloud NVIDIA) escono solo la domanda, i nomi delle manopole
coi loro valori e il verdetto a parole: mai `riferimenti/`, mai gli importi, mai una riga di corse.
La sintesi è costruita per inclusione — si copia solo ciò che è in elenco — e prima di partire passa
da una guardia che cerca gli euro. Se la guardia scatta, non si spedisce niente: si dice di usare un
motore in casa. È la stessa scelta di `ftrun/offusca.py`, applicata al testo invece che ai numeri.

Uso:

    python -m ftrun.orchestratore mosse
    python -m ftrun.orchestratore bozza "e se di notte spostassimo di più?" \\
        --base esempi/scheda_mese_demo.yaml --out /tmp/scheda_nuova.yaml
    python -m ftrun.orchestratore lettura ~/FleetTwin_dati/archivio/mese_demo
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ftrun import linguaggio
from ftrun.scheda import SchedaNonValida, leggi

# --------------------------------------------------------------------------------------------
# Il catalogo delle mosse: ogni voce è una manopola che esiste davvero nella Scheda (formato C).
# `insieme` serve alle mosse che ne muovono più d'una insieme, perché da sole non avrebbero senso.
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Mossa:
    nome: str
    cosa: str
    percorso: tuple = ()
    tipo: str = "numero"                       # numero | intero | scelta | ore_o_mai
    valori: tuple = ()
    minimo: float | None = None
    massimo: float | None = None
    insieme: dict = field(default_factory=dict)   # valore -> {percorso: valore}
    nota: str = ""

    def dominio(self) -> str:
        if self.insieme:
            return "uno fra: " + ", ".join(map(str, self.insieme))
        if self.tipo == "scelta":
            return "uno fra: " + ", ".join(map(str, self.valori))
        if self.tipo == "ore_o_mai":
            return f"ore fra {self.minimo:g} e {self.massimo:g}, oppure la parola \"mai\""
        return f"da {self.minimo:g} a {self.massimo:g}"


# Il primo lunedì di ogni mese del 2026. Fino al 17/12 il catalogo ne aveva tre (giugno, agosto,
# novembre) e «rifai il mese ad aprile» non si poteva tradurre, pur essendoci aprile nel file dei
# giorni. Dicembre manca di proposito: il file dell'anno non arriva al dicembre 2026.
PRIMI_LUNEDI_2026 = (("gennaio", 1, 5), ("febbraio", 2, 2), ("marzo", 3, 2), ("aprile", 4, 6),
                     ("maggio", 5, 4), ("giugno", 6, 1), ("luglio", 7, 6), ("agosto", 8, 3),
                     ("settembre", 9, 7), ("ottobre", 10, 5), ("novembre", 11, 2))

MOSSE: dict[str, Mossa] = {m.nome: m for m in (
    Mossa("veicoli", "quanti veicoli ha la flotta a mezzanotte",
          ("flotta", "veicoli"), "intero", minimo=1, massimo=400),
    Mossa("consumo_permille_km", "quanta batteria consuma un chilometro, in ‰",
          ("flotta", "consumo_permille_km"), minimo=5, massimo=40,
          nota="il valore misurato sui cambi batteria veri è più alto di quello di targa"),
    Mossa("batterie_furgone", "quante batterie cariche porta il furgone a turno",
          ("operatore", "batterie_furgone"), "intero", minimo=1, massimo=60),
    Mossa("soglia_noleggio_permille", "sotto quale carica il veicolo sparisce dal noleggio, in ‰",
          ("flotta", "soglia_noleggio_permille"), "intero", minimo=0, massimo=1000,
          nota="la regola vera è il 10%, cioè 100. Da non confondere con il cambio batteria "
               "obbligatorio (30%, cioè 300), che dice quando il veicolo entra in lista per "
               "l'operatore: questa dice quando sparisce al cliente"),
    Mossa("turno", "orario del turno dell'operatore", tipo="scelta",
          insieme={"18-22": {("operatore", "turni"): [[18, 4]]},
                   "17-23": {("operatore", "turni"): [[17, 6]]},
                   "18-24": {("operatore", "turni"): [[18, 6]]}},
          nota="l'orario è quello del contratto con l'operatore"),
    Mossa("giorni_lavorati", "in quali giorni l'operatore esce", tipo="scelta",
          insieme={"feriali": {("operatore", "giorni_lavorati"): [0, 1, 2, 3, 4]},
                   "sei_giorni": {("operatore", "giorni_lavorati"): [0, 1, 2, 3, 4, 5]},
                   "tutti": {("operatore", "giorni_lavorati"): [0, 1, 2, 3, 4, 5, 6]}}),
    Mossa("tetto_spostamenti_per_turno", "quanti veicoli al massimo l'operatore sposta in un turno",
          ("candidati", "piano_di_oggi", "spostamenti_massimi_per_turno"), "intero", minimo=0, massimo=20,
          nota="il valore tarato è 5; con i layout si è provato 7"),
    Mossa("ore_fermo_per_spostamento", "dopo quante ore da fermo un veicolo si sposta",
          ("candidati", "piano_di_oggi", "ore_fermo_per_spostamento"), "ore_o_mai", minimo=1, massimo=1000,
          nota="168 ore = i 7 giorni della regola vera; \"mai\" spegne gli spostamenti"),
    Mossa("destinazione_spostamento", "dove l'operatore porta un veicolo fermo",
          ("candidati", "piano_di_oggi", "destinazione_spostamento"), "scelta",
          valori=("centro", "domanda", "zone_bonus"),
          nota="zone_bonus è la regola vera: quasi tutti gli spostamenti misurati vanno lì"),
    Mossa("cambio_batteria_obbligatorio_permille", "sotto quale carica il cambio batteria è obbligatorio, in ‰",
          ("candidati", "piano_di_oggi", "cambio_batteria_obbligatorio_permille"), minimo=0, massimo=1000),
    Mossa("piani", "cosa si confronta: il solo piano di oggi, o la griglia dei 36 piani",
          ("candidati", "piani"), "scelta", valori=("baseline", "griglia36")),
    Mossa("domanda_moltiplicata", "quanto si moltiplica la domanda latente (eventi, marketing)",
          ("mondo", "scenario", "demand_scale"), minimo=0.5, massimo=2.0),
    Mossa("mese_simulato", "quale mese vero si gioca", tipo="scelta",
          insieme={f"{nome}_2026": {("mondo", "scenario", "month"): numero,
                                    ("mondo", "giornate", "prima_data"): f"2026-{numero:02d}-{lunedi:02d}",
                                    ("mondo", "giornate", "giorno_settimana"): 0}
                   for nome, numero, lunedi in PRIMI_LUNEDI_2026},
          nota="la prima data è il primo lunedì del mese; le date devono esserci nel file dei giorni: "
               "se il file finisce prima della fine del mese, la Scheda viene rifiutata e va chiesto "
               "un mese più corto (giorni_del_mese)"),
    Mossa("giorni_del_mese", "quanti giorni di fila dura il mese vero",
          ("mese", "giorni"), "intero", minimo=1, massimo=31),
    Mossa("versioni_di_domani", "quante versioni di domani prova ogni notte il gemello",
          ("mese", "versioni_di_domani"), "intero", minimo=1, massimo=512),
    Mossa("peso_batteria", "quanto conta, nella scelta notturna, la batteria lasciata a fine giornata",
          ("mese", "stato_lasciato", "peso_batteria"), minimo=0, massimo=1,
          nota="0 = il gemello è miope e guarda solo domani; 0,1 = dieci punti di quota servita per un punto di batteria"),
    Mossa("peso_dispersione", "quanto conta, nella scelta notturna, tenere la flotta sparsa",
          ("mese", "stato_lasciato", "peso_dispersione"), minimo=0, massimo=1),
    Mossa("metrica", "cosa si massimizza", ("obiettivo", "metrica"), "scelta",
          valori=("service", "turnover", "moved", "margin"),
          nota="margin vuole l'economia nella Scheda, che di solito è null"),
    Mossa("seme_del_mese", "quale dei semi si gioca, per dire se una differenza è vera o è rumore",
          tipo="scelta",
          insieme={i: {("mese", "seme_notte"): i * 100_000, ("mese", "seme_giornata_vera"): i}
                   for i in range(1, 9)},
          nota="sono gli otto semi del 14/12: seme_notte e seme_giornata_vera si muovono insieme, "
               "e le giornate vere non devono mai finire fra quelle notturne"),
    Mossa("seme", "il seme degli scenari di una Scheda a giornate: stesso seme, stessi numeri",
          ("esecuzione", "seme"), "intero", minimo=0, massimo=1_000_000),
)}

# I soli blocchi che una mossa può creare se nella Scheda sono `null`: il formato C li dichiara
# «null oppure un blocco». Tutti gli altri devono già esserci, altrimenti la mossa non c'entra
# con questa Scheda (per esempio una mossa sul mese su una Scheda che non è un mese).
CREABILI = {("candidati", "piano_di_oggi"), ("mese", "stato_lasciato")}

RUOLO_BOZZA = """Sei l'Orchestratore di FleetTwin, il gemello digitale di una flotta di scooter a Milano.
Il tuo compito: tradurre la domanda di un manager di flotta in MOSSE scelte SOLO dal catalogo che ricevi.
Regole, senza eccezioni:
- usa solo i nomi di mossa del catalogo, con valori dentro il dominio dichiarato;
- non inventare manopole, non scrivere YAML, non calcolare risultati;
- muovi il meno possibile: le voci che la domanda tocca, non una di più;
- se la domanda non si può tradurre in mosse del catalogo, torna una lista vuota e spiega perché.
Rispondi SOLO con un blocco JSON:
{"mosse": [{"mossa": "<nome>", "valore": <valore>}], "perche": "<una o due frasi in italiano>"}"""

RUOLO_LETTURA = """Sei l'Orchestratore di FleetTwin. Ricevi la domanda da cui è nato il run, il verdetto
del Valutatore (codice fisso: i suoi esiti non si discutono) e i valori delle manopole del run.

Il tuo compito ha due metà, e la seconda è quella che conta.
1. Raccontare in italiano a un manager di flotta com'è andata, in cinque-dieci righe.
2. Dire se il verdetto del Valutatore RISPONDE ALLA DOMANDA di partenza. Il Valutatore sa dire se il
   run è credibile e se il gemello batte il piano di oggi; non sa che cosa era stato chiesto, perché
   la domanda non la vede. Quello lo sai solo tu. Un run può essere «ok» per il Valutatore e non
   rispondere per niente a quello che era stato chiesto: in quel caso lo DEVI dire, chiaramente,
   nella prima riga del racconto.

Metti in «risposta» una di queste tre parole, e nient'altro:
- "risponde"       il verdetto risponde alla domanda di partenza;
- "non risponde"   il run è girato ma parla d'altro: di' subito quale manopola andava mossa;
- "non lo so"      la domanda di partenza non c'è, oppure è troppo vaga per dirlo.

Regole, senza eccezioni:
- non inventare numeri: usa solo quelli che ti arrivano, e se un numero non c'è dillo;
- non ribaltare un esito del Valutatore; se un controllo è fallito, il racconto lo dice;
- usa solo nomi di mossa del catalogo, con valori dentro il dominio;
- proponi un run che risponda al limite più grosso trovato, non un run a caso.
Rispondi SOLO con un blocco JSON:
{"racconto": "<testo italiano>", "risposta": "<risponde|non risponde|non lo so>",
 "mosse_proposte": [{"mossa": "<nome>", "valore": <valore>}], "perche": "<una o due frasi>"}"""

# La guardia cerca IMPORTI, non la parola «euro»: un controllo che si chiama «il conto in euro» può
# uscire, il suo numero no. Quindi: il simbolo, una cifra attaccata a un'unità, una chiave in _eur.
GUARDIA = re.compile(r"""
      €
    | \d[\d.,\s]*(?:euro|eur)\b          # 1.234 euro
    | \b(?:euro|eur)\s*[-−+]?\s*\d        # euro -1234
    | _eur[o]?\b                          # margine_mese_eur, ricavo_per_corsa_euro
    | \b(?:ricavo_per_corsa|costo_ora_turno|costo_km_furgone|costo_token)\b
""", re.I | re.X)
CONTROLLO_ECONOMIA = "il conto in euro"


class MossaNonValida(ValueError):
    """La mossa non esiste, o il valore è fuori dal dominio dichiarato."""


class DatoRiservato(RuntimeError):
    """Stava per uscire un importo verso un motore remoto: non si spedisce."""


# --------------------------------------------------------------------------------------------
# Leggere e scrivere le manopole dentro la Scheda
# --------------------------------------------------------------------------------------------


def _prendi(dati: dict, percorso: tuple):
    d = dati
    for k in percorso:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _posa(dati: dict, percorso: tuple, valore) -> None:
    d = dati
    for i, k in enumerate(percorso[:-1]):
        if not isinstance(d, dict):
            raise MossaNonValida(f"«{'.'.join(percorso[:i])}» non è un blocco")
        # Assente e null sono la stessa cosa nel formato C: «facoltativo, null oppure un blocco».
        if d.get(k) is None:
            if tuple(percorso[:i + 1]) not in CREABILI:
                raise MossaNonValida(f"questa Scheda non ha il blocco «{'.'.join(percorso[:i + 1])}», "
                                     "e non è uno di quelli che l'Orchestratore può creare")
            d[k] = {}
        d = d[k]
    if not isinstance(d, dict):
        raise MossaNonValida(f"«{'.'.join(percorso[:-1])}» non è un blocco")
    d[percorso[-1]] = valore


def _valore_pulito(m: Mossa, valore):
    """Il valore come deve finire nella Scheda, o MossaNonValida con il motivo."""
    if m.insieme:
        if valore not in m.insieme:
            raise MossaNonValida(f"{m.nome}: «{valore}» non è {m.dominio()}")
        return valore
    if m.tipo == "scelta":
        if valore not in m.valori:
            raise MossaNonValida(f"{m.nome}: «{valore}» non è {m.dominio()}")
        return valore
    if m.tipo == "ore_o_mai" and isinstance(valore, str):
        if valore.strip().lower() != "mai":
            raise MossaNonValida(f"{m.nome}: «{valore}» non è {m.dominio()}")
        return "mai"
    if isinstance(valore, bool) or not isinstance(valore, (int, float)):
        raise MossaNonValida(f"{m.nome}: «{valore}» non è un numero ({m.dominio()})")
    if m.tipo == "intero":
        if float(valore) != int(valore):
            raise MossaNonValida(f"{m.nome}: «{valore}» non è intero")
        valore = int(valore)
    elif not isinstance(valore, int):
        valore = float(valore)            # un 168 resta 168, non diventa 168.0: la Scheda si legge
    if (m.minimo is not None and valore < m.minimo) or (m.massimo is not None and valore > m.massimo):
        raise MossaNonValida(f"{m.nome}: {valore} è fuori dominio ({m.dominio()})")
    return valore


def applica(dati: dict, mosse: list) -> tuple[list, list]:
    """Applica le mosse valide a `dati` (modificato sul posto). Torna (applicate, scartate)."""
    applicate, scartate = [], []
    for voce in mosse:
        if not isinstance(voce, dict) or "mossa" not in voce:
            scartate.append({"mossa": str(voce)[:60], "motivo": "forma non riconosciuta: serve {mossa, valore}"})
            continue
        nome, valore = str(voce.get("mossa")), voce.get("valore")
        m = MOSSE.get(nome)
        if m is None:
            scartate.append({"mossa": nome, "valore": valore,
                             "motivo": "non è una mossa del catalogo (manopola inventata)"})
            continue
        try:
            pulito = _valore_pulito(m, valore)
            prima = _prendi(dati, m.percorso) if m.percorso else None
            if m.insieme:
                for percorso, v in m.insieme[pulito].items():
                    _posa(dati, percorso, v)
            else:
                _posa(dati, m.percorso, pulito)
        except MossaNonValida as e:
            scartate.append({"mossa": nome, "valore": valore, "motivo": str(e)})
            continue
        applicate.append({"mossa": nome, "valore": pulito, "prima": prima, "cosa": m.cosa})
    return applicate, scartate


def valori_di_adesso(dati: dict) -> dict:
    """Il valore attuale di ogni manopola del catalogo, `null` dove la Scheda non la usa."""
    fuori = {}
    for nome, m in MOSSE.items():
        if m.insieme:
            attuali = {p: _prendi(dati, p) for p in {p for v in m.insieme.values() for p in v}}
            fuori[nome] = next((v for v, voci in m.insieme.items()
                                if all(attuali.get(p) == x for p, x in voci.items())), None)
        else:
            fuori[nome] = _prendi(dati, m.percorso)
    return fuori


def catalogo_per_il_motore() -> list:
    return [{"mossa": m.nome, "cosa": m.cosa, "valori ammessi": m.dominio(),
             **({"nota": m.nota} if m.nota else {})} for m in MOSSE.values()]


# --------------------------------------------------------------------------------------------
# La guardia sulla riservatezza
# --------------------------------------------------------------------------------------------


def controlla_riservatezza(payload: str, motore) -> None:
    """Con un motore remoto, niente importi. Non si spedisce e si dice dove si è inciampato."""
    if not getattr(motore, "remoto", False):
        return
    t = GUARDIA.search(payload)
    if t:
        intorno = payload[max(0, t.start() - 60):t.start() + 60].replace("\n", " ")
        raise DatoRiservato(
            f"la sintesi conterrebbe un importo, e il motore «{motore.nome}» è fuori da questa macchina.\n"
            f"  …{intorno}…\n"
            "Non spedisco niente. Usa un motore in casa (FTRUN_LLM_URL=http://localhost:…) "
            "oppure togli l'importo dalla sintesi.")


# --------------------------------------------------------------------------------------------
# Primo mezzo giro: la domanda diventa una bozza di Scheda
# --------------------------------------------------------------------------------------------


@dataclass
class Bozza:
    dati: dict
    nome: str
    applicate: list
    scartate: list
    perche: str
    base: Path


def _nome_del_run(base_nome: str, applicate: list) -> str:
    pezzi = []
    for a in applicate:
        v = str(a["valore"]).replace(".", "").replace("-", "_")
        pezzi.append(f"{a['mossa'][:14]}{v[:10]}")
    coda = "_".join(pezzi)[:46] if pezzi else "bozza"
    nome = re.sub(r"[^a-z0-9_]+", "_", f"{base_nome}_{coda}".lower()).strip("_")
    return re.sub(r"_+", "_", nome)


def _con_la_domanda(dati: dict, domanda: str) -> dict:
    """Mette `domanda` subito dopo `descrizione`, perché viaggi fino all'Archivio.

    In testa alla bozza la domanda c'è già, ma come commento, e l'Archivio riscrive la Scheda con
    `yaml.safe_dump`: i commenti si perdono. Senza questa voce, a fine run il modello leggerebbe il
    verdetto senza sapere a che cosa doveva rispondere — che è l'unica cosa che il Valutatore non
    può dirgli. Voce facoltativa: una Scheda senza non è meno valida.
    """
    fuori, messa = {}, False
    for k, v in dati.items():
        fuori[k] = v
        if k in ("descrizione", "nome") and not messa:
            fuori["domanda"] = domanda.strip()
            messa = True
    if not messa:
        fuori["domanda"] = domanda.strip()
    return fuori


def bozza(domanda: str, base: Path, motore, modello_citta: str | None = None) -> Bozza:
    """Dalla domanda a parole a una bozza di Scheda valida, partendo da una Scheda approvata."""
    base = Path(base).expanduser()
    partenza = leggi(base, modello_citta)             # la base dev'essere valida: se non lo è, si ferma qui
    dati = yaml.safe_load(base.read_text())
    if modello_citta:
        dati["mondo"]["modello_citta"] = modello_citta
    richiesta = json.dumps({
        "domanda": domanda,
        "scheda di partenza": {"nome": partenza.nome, "descrizione": dati.get("descrizione"),
                               "è un mese vero": "mese" in dati},
        "manopole adesso": valori_di_adesso(dati),
        "catalogo delle mosse": catalogo_per_il_motore(),
    }, ensure_ascii=False, indent=1)
    controlla_riservatezza(richiesta, motore)
    risposta = motore.chiedi(RUOLO_BOZZA, richiesta)
    mosse = risposta.get("mosse") or []
    if not isinstance(mosse, list):
        raise linguaggio.RispostaNonValida(f"«mosse» non è una lista: {str(mosse)[:200]}")
    applicate, scartate = applica(dati, mosse)
    dati["nome"] = _nome_del_run(partenza.nome, applicate)
    dati = _con_la_domanda(dati, domanda)
    return Bozza(dati=dati, nome=dati["nome"], applicate=applicate, scartate=scartate,
                 perche=str(risposta.get("perche") or "").strip(), base=base)


def scrivi_bozza(b: Bozza, dove: Path, domanda: str, motore) -> Path:
    """Scrive la bozza con la sua intestazione e la ricontrolla con `ftrun.scheda`."""
    dove = Path(dove).expanduser()
    righe = ["# BOZZA — da approvare a mano prima di lanciarla (formato C: la Scheda la approva una persona).",
             f"# Scritta da `python -m ftrun.orchestratore bozza` con il motore «{motore.nome}».",
             f"# Domanda: {domanda}",
             f"# Partita da: {b.base}"]
    for a in b.applicate:
        righe.append(f"#   mossa: {a['mossa']} {a['prima']!r} → {a['valore']!r}  ({a['cosa']})")
    for s in b.scartate:
        righe.append(f"#   SCARTATA: {s['mossa']} — {s['motivo']}")
    if b.perche:
        righe.append(f"# Perché: {b.perche}")
    dove.write_text("\n".join(righe) + "\n\n" + yaml.safe_dump(b.dati, sort_keys=False, allow_unicode=True))
    leggi(dove, b.dati["mondo"].get("modello_citta"))     # se la bozza non è valida, salta qui
    return dove


# --------------------------------------------------------------------------------------------
# Secondo mezzo giro: il verdetto diventa un racconto e una proposta
# --------------------------------------------------------------------------------------------


def sintesi_del_run(cartella: Path, riservato: bool = True) -> dict:
    """Quello che l'Orchestratore ha il permesso di sapere di un run. Costruita per inclusione.

    `riservato` (il caso normale) toglie il controllo del conto in euro: resta il suo esito, che è
    un'informazione utile, senza nessun importo.
    """
    cartella = Path(cartella).expanduser()
    verdetto = json.loads((cartella / "verdetto.json").read_text())
    scheda = yaml.safe_load((cartella / "scheda.yaml").read_text()) if (cartella / "scheda.yaml").is_file() else {}
    controlli = []
    for c in verdetto.get("controlli", []):
        voce = {"controllo": c.get("controllo"), "esito": c.get("esito"),
                "spiegazione": c.get("spiegazione"), "misura": c.get("misura")}
        if riservato and str(c.get("controllo", "")).strip().lower() == CONTROLLO_ECONOMIA:
            voce["misura"] = None
            voce["spiegazione"] = ("importi tolti dalla sintesi: l'economia vera non esce da questa macchina. "
                                   "L'esito del controllo resta quello scritto qui sopra.")
        controlli.append(voce)
    limiti = [{"controllo": l.get("controllo"), "spiegazione": l.get("spiegazione")}
              for l in verdetto.get("limiti_dichiarati", [])]
    return {
        "run": verdetto.get("run"),
        "verdetto": {"stato": (verdetto.get("verdetto") or {}).get("stato"),
                     "motivi": (verdetto.get("verdetto") or {}).get("motivi", [])},
        "controlli": controlli,
        "limiti dichiarati": limiti,
        "manopole del run": valori_di_adesso(scheda) if scheda else {},
        "è un mese vero": "mese" in scheda,
        "domanda di partenza": scheda.get("domanda"),   # None per i run compilati a mano
    }


RISPOSTE = ("risponde", "non risponde", "non lo so")


@dataclass
class Lettura:
    racconto: str
    risposta: str                 # una di RISPOSTE: il verdetto risponde alla domanda di partenza?
    proposte: list
    scartate: list
    perche: str
    sintesi: dict


def lettura(cartella: Path, motore) -> Lettura:
    """Legge Archivio e verdetto e torna il racconto in italiano più le mosse del prossimo run."""
    sintesi = sintesi_del_run(cartella, riservato=getattr(motore, "remoto", False))
    richiesta = json.dumps({"risultato del run": sintesi,
                            "catalogo delle mosse": catalogo_per_il_motore()},
                           ensure_ascii=False, indent=1)
    controlla_riservatezza(richiesta, motore)
    risposta = motore.chiedi(RUOLO_LETTURA, richiesta)
    racconto = str(risposta.get("racconto") or "").strip()
    if not racconto:
        raise linguaggio.RispostaNonValida("il motore non ha scritto nessun racconto")
    detto = str(risposta.get("risposta") or "").strip().lower()
    # Se il modello non si pronuncia, o si inventa una quarta parola, vale «non lo so»: non si
    # trasforma un silenzio in un sì.
    detto = detto if detto in RISPOSTE else "non lo so"
    if sintesi.get("domanda di partenza") is None:
        detto = "non lo so"       # senza la domanda non c'è niente a cui rispondere
    proposte = risposta.get("mosse_proposte") or []
    if not isinstance(proposte, list):
        raise linguaggio.RispostaNonValida(f"«mosse_proposte» non è una lista: {str(proposte)[:200]}")
    # Le proposte si controllano sul catalogo come le altre, ma su una copia: qui non si scrive niente.
    finte = yaml.safe_load(yaml.safe_dump(
        yaml.safe_load((Path(cartella).expanduser() / "scheda.yaml").read_text())))
    buone, scartate = applica(finte, proposte)
    return Lettura(racconto=racconto, risposta=detto, proposte=buone, scartate=scartate,
                   perche=str(risposta.get("perche") or "").strip(), sintesi=sintesi)


def scrivi_lettura(l: Lettura, cartella: Path, motore) -> Path:
    cartella = Path(cartella).expanduser()
    righe = [f"# Lettura del run `{l.sintesi.get('run')}`", "",
             f"Scritta da `python -m ftrun.orchestratore lettura` con il motore «{motore.nome}». "
             "Il verdetto resta quello del Valutatore, che è codice fisso: qui c'è solo il racconto.", "",
             f"**Verdetto del Valutatore: {l.sintesi['verdetto']['stato']}**", ""]
    for m in l.sintesi["verdetto"]["motivi"]:
        righe.append(f"- {m}")
    domanda = l.sintesi.get("domanda di partenza")
    # La scritta sta fuori dalla parentesi graffa di proposito: dentro un f-string una barra
    # rovesciata e' un errore di sintassi fino a Python 3.11 compreso, e su Leonardo c'e' il 3.11.
    senza_domanda = "— (Scheda compilata a mano: non c'è)"
    righe += ["", f"**Domanda di partenza:** {domanda if domanda else senza_domanda}",
              "", f"**Quel verdetto risponde alla domanda? {l.risposta.upper()}**",
              "", "_Il verdetto è del Valutatore, che è codice fisso e non vede la domanda. "
              "Se risponda o no a quello che era stato chiesto è il giudizio dell'Orchestratore, "
              "e vale quanto vale: leggilo, non fidartene._",
              "", "## Com'è andata", "", l.racconto, "", "## Il prossimo run", ""]
    if l.proposte:
        for p in l.proposte:
            righe.append(f"- `{p['mossa']}`: {p['prima']!r} → {p['valore']!r} — {p['cosa']}")
        if l.perche:
            righe += ["", f"Perché: {l.perche}"]
        righe += ["", "Da provare così (la Scheda resta da approvare a mano):", "",
                  "```bash", "python -m ftrun.orchestratore bozza \"<la domanda>\" \\",
                  f"    --base {cartella / 'scheda.yaml'} --out /tmp/scheda_nuova.yaml", "```"]
    else:
        righe.append("Nessuna proposta dentro il catalogo delle mosse.")
    if l.scartate:
        righe += ["", "## Proposte scartate", ""]
        for s in l.scartate:
            righe.append(f"- `{s['mossa']}` = `{s.get('valore')}` — {s['motivo']}")
    f = cartella / "lettura.md"
    f.write_text("\n".join(righe) + "\n")
    return f


# --------------------------------------------------------------------------------------------
# Riga di comando
# --------------------------------------------------------------------------------------------


def _stampa_mosse() -> None:
    print("Le manopole che l'Orchestratore può girare (ognuna è una voce vera della Scheda):\n")
    for m in MOSSE.values():
        dove = ".".join(m.percorso) if m.percorso else "+".join(
            ".".join(p) for p in next(iter(m.insieme.values())))
        print(f"  {m.nome}\n      {m.cosa}\n      {m.dominio()}\n      Scheda: {dove}"
              + (f"\n      {m.nota}" if m.nota else ""))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="L'Orchestratore: domanda → Scheda, verdetto → racconto.")
    p.add_argument("--url", help="indirizzo del servizio compatibile OpenAI (o FTRUN_LLM_URL)")
    p.add_argument("--modello", help="id del modello (o FTRUN_LLM_MODELLO)")
    s = p.add_subparsers(dest="comando", required=True)
    s.add_parser("mosse", help="stampa il catalogo delle manopole")
    b = s.add_parser("bozza", help="dalla domanda a una bozza di Scheda")
    b.add_argument("domanda")
    b.add_argument("--base", required=True, type=Path, help="la Scheda approvata da cui si parte")
    b.add_argument("--out", type=Path, help="dove scrivere la bozza (predefinito: accanto alla base)")
    b.add_argument("--modello-citta", help="sostituisce mondo.modello_citta (come in ftrun.scheda)")
    r = s.add_parser("lettura", help="dal verdetto di un run al racconto e alla proposta")
    r.add_argument("cartella", type=Path, help="la cartella del run nell'Archivio")
    a = p.parse_args(argv)

    if a.comando == "mosse":
        _stampa_mosse()
        return 0
    try:
        motore = linguaggio.da_ambiente(a.url, a.modello)
    except linguaggio.MotoreNonConfigurato as e:
        print(e, file=sys.stderr)
        return 2
    try:
        if a.comando == "bozza":
            bz = bozza(a.domanda, a.base, motore, a.modello_citta)
            dove = a.out or Path(a.base).expanduser().with_name(f"{bz.nome}.yaml")
            f = scrivi_bozza(bz, dove, a.domanda, motore)
            print(f"bozza: {f}")
            for x in bz.applicate:
                print(f"  mossa: {x['mossa']} {x['prima']!r} → {x['valore']!r}")
            for x in bz.scartate:
                print(f"  SCARTATA: {x['mossa']} — {x['motivo']}", file=sys.stderr)
            if bz.perche:
                print(f"  perché: {bz.perche}")
            print("  da approvare a mano prima di lanciarla.")
        else:
            lt = lettura(a.cartella, motore)
            f = scrivi_lettura(lt, a.cartella, motore)
            print(f"lettura: {f}\n")
            print(lt.racconto)
    except (SchedaNonValida, DatoRiservato, linguaggio.RispostaNonValida, MossaNonValida) as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
