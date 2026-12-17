"""Far evolvere il prompt dell'Orchestratore con GEPA, misurando con l'esame che già abbiamo.

A COSA SERVE. `RUOLO_BOZZA` (in `ftrun/orchestratore.py`) è il testo che spiega al modello come
tradurre la domanda di un manager di flotta in mosse. È una stringa, e si può scrivere meglio. Il
problema è sapere *se* una riscrittura è migliore: il 16/12/2026 ho aggiunto due righe a mano,
pensandoci sopra e con la causa dell'errore davanti agli occhi, e il risultato è stato un caso
risolto e due casi rotti — treno da 0,944 a 0,778. La messa a punto a mano giudica una modifica sul
caso che vuole aggiustare e non vede i danni collaterali.

GEPA fa per mestiere la cosa che manca: propone una riscrittura, la prova su un gruppo di casi, e
la tiene solo se il totale migliora. Qui dentro c'è l'innesto fra GEPA e l'esame: niente di nuovo
da misurare, nessuna seconda copia del formato C, nessun compilatore in più. Il candidato è il
prompt, il punteggio è quello dell'esame.

COME SI LEGANO LE TRE COSE.

    casi (esempi/domande/*.yaml) ──► ftrun.esame.valuta ──► punteggio + diagnostica
                                                                   │
    RUOLO_BOZZA ──► GEPA ──► riscrittura ──────────────────────────┘
                     ▲                                             │
                     └──── il modello che riflette legge la diagnostica

Il modello che traduce e quello che riflette sono **lo stesso oggetto** di `ftrun/linguaggio.py`:
nessuna dipendenza da `litellm`, nessun servizio a pagamento, e la riflessione si fa con lo stesso
modello a pesi aperti del resto del progetto. GEPA accetta un oggetto chiamabile, e qui gliene
diamo uno.

LE PARTIZIONI, E PERCHÉ IL COLLAUDO NON SI TOCCA. GEPA vede il **treno** (da cui impara) e la
**messa a punto** (con cui sceglie fra i candidati). Il **collaudo** non entra qui dentro: si apre
una volta sola, alla fine, con `confronta()`, che misura il prompt di partenza e quello scelto
sugli stessi casi. Un gruppo di casi guardato durante la messa a punto non è più un giudice.

RISERVATEZZA. Il modello che riflette legge la diagnostica dell'esame, che è la cosa più ricca che
esca da questo progetto verso un modello. Due difese: la diagnostica passa già da
`controlla_riservatezza` dentro `esame.valuta`, e qui la guardia si rimette **sul prompt intero di
riflessione**, cioè su tutto quello che GEPA ha impacchettato. Con un motore remoto, se là dentro
compare un importo non si spedisce niente.

IL CRITERIO DI RIUSCITA, SCRITTO PRIMA DI LANCIARE. Il punteggio del treno è già 0,944: non è lì
che si vince. La domanda è se esiste un prompt che chiude i casi difficili **senza rompere quelli
facili**. Quindi il prompt scelto si tiene solo se, sul collaudo, non peggiora nessun caso che il
prompt di partenza faceva giusto. `confronta()` stampa proprio quella riga.

Uso:

    # una prova a secco, senza rete: si vede che il giro gira
    python -m ftrun.evoluzione --motore finto --budget 12

    # il giro vero, con il modello acceso (serve FTRUN_LLM_URL / FTRUN_LLM_MODELLO / la chiave)
    python -m ftrun.evoluzione --budget 150 --uscita ~/FleetTwin_dati/evoluzione

    # il giudizio finale, una volta sola, sui casi tenuti chiusi
    python -m ftrun.evoluzione --confronta ~/FleetTwin_dati/evoluzione/prompt-scelto.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ftrun import esame, linguaggio
from ftrun.orchestratore import RUOLO_BOZZA, controlla_riservatezza

# Quello che GEPA dice al modello che riflette prima di mostrargli la diagnostica. Sta qui, in
# italiano, perché il prompt da far evolvere è in italiano e il modello deve restare nella stessa
# lingua: una riscrittura in inglese di un prompt italiano è già un cambiamento che non abbiamo
# chiesto.
OBIETTIVO = (
    "Scrivere le istruzioni che fanno tradurre a un modello la domanda di un manager di flotta "
    "in mosse scelte da un catalogo chiuso, senza inventare manopole e senza muovere quelle che "
    "la domanda non chiede di cambiare."
)
BACKGROUND = (
    "Il testo da migliorare è il ruolo di sistema dell'Orchestratore di FleetTwin, e resta in "
    "italiano. Il modello che lo riceve deve rispondere SOLO con un blocco JSON "
    '{\"mosse\": [{\"mossa\": \"<nome>\", \"valore\": <valore>}], \"perche\": \"<una o due frasi>\"}: '
    "questo contratto non si cambia, perché il resto del programma legge quel blocco. "
    "Le regole che contano: si usano solo i nomi del catalogo che arriva nella richiesta; si muove "
    "il meno possibile; una parola nominata nella domanda non è di per sé un ordine di muovere la "
    "manopola corrispondente; una domanda che il catalogo non sa tradurre vuole una lista vuota e "
    "una spiegazione. Attenzione agli effetti collaterali: una regola che chiude un caso difficile "
    "non deve far smettere il modello di muovere le manopole quando la domanda gliele chiede."
)

# Il ruolo di chi riflette deve dire, prima di tutto, che NON è il suo turno di rispondere alla
# domanda del manager. Succede davvero: il 16/12/2026, alla prima prova, un modello da trenta
# miliardi ha risposto con un blocco di mosse — ha fatto il compito del traduttore invece del
# proprio, e quel blocco è diventato un candidato prompt, cioè spazzatura. La cura vera è dare
# questo mestiere a un modello più bravo (`--modello-riflessione`), ma dirlo chiaramente aiuta.
RUOLO_RIFLESSIONE = (
    "Sei un ingegnere che migliora le ISTRUZIONI di un sistema. Quello che ricevi contiene le "
    "istruzioni di adesso e come sono andate su una serie di casi: domande di un manager di flotta "
    "e mosse che il sistema ha prodotto.\n"
    "ATTENZIONE: non devi rispondere a quelle domande, e non devi produrre mosse. Non è il tuo "
    "turno di tradurre: il tuo lavoro è riscrivere le istruzioni che hanno fatto sbagliare.\n"
    "Rispondi in italiano, con il nuovo testo delle istruzioni dentro un blocco delimitato da tre "
    "apici, e nient'altro. Il testo dev'essere un'istruzione rivolta a chi traduce, non un elenco "
    "di mosse e non un blocco di dati."
)


def valutatore(motore, modello_citta: str | None = None):
    """La funzione che GEPA chiama per dare un voto a un candidato su un caso.

    GEPA vuole `(candidato, caso) -> (punteggio, diagnostica)`. L'esame ha già quella firma: qui si
    aggiunge solo il giro delle chiavi, perché la diagnostica che vede chi riflette dev'essere
    leggibile da un modello, non la nostra struttura interna.

    **Il secondo parametro si chiama `example`, in inglese, e non è una svista**: GEPA guarda i
    nomi dei parametri del valutatore e passa il caso solo se ne trova uno che si chiama così
    (`_filter_kwargs` in `gepa/optimize_anything.py`). Chiamandolo `caso` il valutatore verrebbe
    chiamato senza il caso e si romperebbe. Dentro torna a chiamarsi caso.
    """
    def valuta(candidato: str, example) -> tuple[float, dict]:
        caso = example
        esito = esame.valuta(candidato, caso, motore, modello_citta)
        return esito.punteggio, {
            "caso": esito.caso,
            "stadio": esito.stadio,
            "punteggio": esito.punteggio,
            **esito.diagnostica,
        }
    return valuta


def riflettore(motore):
    """Il nostro motore, vestito come il modello che GEPA usa per riflettere.

    GEPA passa una stringa, oppure una lista di messaggi come quelli di un'API di chat, e si
    aspetta indietro del testo. Qui si separano le due forme, si rimette la guardia sulla
    riservatezza su tutto quello che sta per partire, e si chiede testo libero: chiedere un blocco
    di dati a chi deve scrivere un prompt lo farebbe rispondere male.
    """
    def riflette(prompt) -> str:
        if isinstance(prompt, str):
            sistema, utente = RUOLO_RIFLESSIONE, prompt
        else:
            pezzi = {"sistema": [], "utente": []}
            for messaggio in prompt:
                dove = "sistema" if messaggio.get("role") == "system" else "utente"
                pezzi[dove].append(str(messaggio.get("content", "")))
            sistema = "\n\n".join(pezzi["sistema"]) or RUOLO_RIFLESSIONE
            utente = "\n\n".join(pezzi["utente"])
        controlla_riservatezza(sistema + "\n" + utente, motore)
        return motore.chiedi_testo(sistema, utente)
    return riflette


def evolvi(treno: list, pareto: list, motore, budget: int = 150,
           minibatch: int = 3, uscita: Path | None = None,
           seme: str = RUOLO_BOZZA, modello_citta: str | None = None,
           motore_riflessione=None):
    """Fa girare GEPA e torna `(prompt scelto, risultato)`.

    `gepa` si importa qui dentro e non in cima di proposito: è la dipendenza del solo pilota, e il
    resto di `ftrun` deve continuare a girare su una macchina che non ce l'ha.

    I DUE MESTIERI, E PERCHÉ POSSONO VOLERE DUE MODELLI. `motore` traduce le domande in mosse: è il
    modello che stiamo misurando, e dev'essere quello che poi gira in produzione, altrimenti il
    punteggio non parla di niente. `motore_riflessione` fa il lavoro difficile: legge come sono
    andati i casi e riscrive le istruzioni. Conviene che sia il più bravo che abbiamo, e costa
    poco — una chiamata ogni minibatch, non una per caso. Se non si passa, riflette lo stesso
    modello che traduce: funziona, ma è come farsi correggere il compito da chi l'ha scritto.
    """
    try:
        import gepa.optimize_anything as oa
    except ImportError as e:                                     # pragma: no cover - dipende dall'ambiente
        raise SystemExit(
            "manca il pacchetto `gepa`, che serve solo a questo pilota:\n"
            "    pip install -r requisiti-gepa.txt\n"
            "Senza, l'esame e l'Orchestratore funzionano lo stesso.") from e

    risultato = oa.optimize_anything(
        seed_candidate=seme,
        evaluator=valutatore(motore, modello_citta),
        dataset=treno,
        valset=pareto,
        objective=OBIETTIVO,
        background=BACKGROUND,
        config=oa.GEPAConfig(
            engine=oa.EngineConfig(
                max_metric_calls=budget,
                # Mai in parallelo: le chiamate vanno tutte allo stesso servizio, che ha un tetto
                # di richieste al minuto, e un giro che si fa superare dal tetto non è ripetibile.
                parallel=False,
                run_dir=str(uscita) if uscita else None,
                seed=7,
                display_progress_bar=False,
            ),
            reflection=oa.ReflectionConfig(
                reflection_lm=riflettore(motore_riflessione or motore),
                reflection_minibatch_size=minibatch,
                # Un caso già perfetto non insegna niente a chi riflette, e costa una chiamata.
                skip_perfect_score=True,
                perfect_score=1.0,
            ),
        ),
    )
    scelto = risultato.best_candidate
    if isinstance(scelto, dict):                                 # pragma: no cover - seme a più parti
        scelto = next(iter(scelto.values()))
    return scelto, risultato


def confronta(seme: str, scelto: str, casi: list, motore, modello_citta: str | None = None) -> dict:
    """Il giudizio finale: gli stessi casi, i due prompt, caso per caso.

    Il numero che conta non è la media: è **quanti casi il prompt scelto rompe**. Un prompt che
    guadagna due casi e ne rompe due non va messo in produzione, perché i casi che rompe erano
    cose che funzionavano.
    """
    valuta = valutatore(motore, modello_citta)
    righe = []
    for caso in casi:
        prima, _ = valuta(seme, caso)
        dopo, info = valuta(scelto, caso)
        righe.append({"caso": caso.nome, "prima": prima, "dopo": dopo,
                      "stadio_dopo": info["stadio"]})
    rotti = [r for r in righe if r["dopo"] < r["prima"]]
    vinti = [r for r in righe if r["dopo"] > r["prima"]]
    return {
        "casi": len(righe),
        "media_prima": sum(r["prima"] for r in righe) / len(righe) if righe else 0.0,
        "media_dopo": sum(r["dopo"] for r in righe) / len(righe) if righe else 0.0,
        "vinti": [r["caso"] for r in vinti],
        "rotti": [r["caso"] for r in rotti],
        "si_tiene": not rotti and bool(vinti),
        "righe": righe,
    }


def _stampa_confronto(c: dict) -> None:
    print(f"Casi: {c['casi']}   media prima: {c['media_prima']:.3f}   "
          f"dopo: {c['media_dopo']:.3f}")
    for r in c["righe"]:
        segno = "  " if r["dopo"] == r["prima"] else ("+ " if r["dopo"] > r["prima"] else "- ")
        print(f"{segno}{r['caso']:<34} {r['prima']:.2f} -> {r['dopo']:.2f}  {r['stadio_dopo']}")
    print()
    print(f"vinti: {c['vinti'] or 'nessuno'}")
    print(f"rotti: {c['rotti'] or 'nessuno'}")
    print("SI TIENE" if c["si_tiene"] else
          "NON SI TIENE: " + ("rompe casi che funzionavano" if c["rotti"] else "non guadagna niente"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Fa evolvere il prompt dell'Orchestratore con GEPA, "
                                            "misurando con l'esame.")
    p.add_argument("--casi", default="esempi/domande", help="la cartella dei casi")
    p.add_argument("--motore", default="ambiente", choices=("ambiente", "finto"))
    p.add_argument("--budget", type=int, default=150, help="quante valutazioni può spendere GEPA")
    p.add_argument("--minibatch", type=int, default=3, help="quanti casi legge chi riflette, per volta")
    p.add_argument("--uscita", type=Path, help="dove GEPA scrive il suo diario e dove finisce il prompt")
    p.add_argument("--confronta", type=Path, metavar="PROMPT",
                   help="salta l'evoluzione: apre il COLLAUDO e confronta questo prompt con quello "
                        "di partenza. Si fa una volta sola, alla fine")
    p.add_argument("--modello-riflessione", metavar="MODELLO",
                   help="un modello diverso, e possibilmente più bravo, per chi riflette sul "
                        "prompt: traduce il modello di FTRUN_LLM_MODELLO, riflette questo")
    p.add_argument("--modello-citta", help="sostituisce mondo.modello_citta (sul cluster)")
    a = p.parse_args(argv)

    percorsi = sorted(Path(a.casi).glob("*.yaml"))
    motore = (linguaggio.MotoreFinto([{"mosse": [], "perche": "motore finto"}] * 2000)
              if a.motore == "finto" else linguaggio.da_ambiente())
    # Stesso indirizzo e stessa chiave, modello diverso: cambia solo chi riflette.
    riflessione = (linguaggio.da_ambiente(modello=a.modello_riflessione)
                   if a.modello_riflessione and a.motore != "finto" else None)

    if a.confronta:
        collaudo = esame.leggi_casi(percorsi, "collaudo")
        c = confronta(RUOLO_BOZZA, a.confronta.read_text(encoding="utf-8"), collaudo,
                      motore, a.modello_citta)
        _stampa_confronto(c)
        return 0 if c["si_tiene"] else 1

    treno = esame.leggi_casi(percorsi, "treno")
    pareto = esame.leggi_casi(percorsi, "pareto")
    print(f"Treno: {len(treno)} casi, messa a punto: {len(pareto)}. "
          f"Budget: {a.budget} valutazioni.")
    print(f"Traduce: {motore.nome}.")
    print(f"Riflette: {riflessione.nome if riflessione else motore.nome}"
          f"{'' if riflessione else '  (lo stesso: --modello-riflessione ne mette uno più bravo)'}")
    scelto, risultato = evolvi(treno, pareto, motore, a.budget, a.minibatch,
                               a.uscita, modello_citta=a.modello_citta,
                               motore_riflessione=riflessione)
    if a.uscita:
        a.uscita.mkdir(parents=True, exist_ok=True)
        (a.uscita / "prompt-scelto.txt").write_text(scelto, encoding="utf-8")
        print(f"\nprompt scelto: {a.uscita / 'prompt-scelto.txt'}")
    print("\n--- il prompt scelto ---")
    print(scelto)
    print("\nAdesso, e una volta sola: --confronta <prompt> apre il collaudo.")
    return 0


if __name__ == "__main__":                                       # pragma: no cover
    sys.exit(main())
