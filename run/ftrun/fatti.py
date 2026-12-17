"""Le frasi sul verdetto: le scrive il codice, il modello linguistico sceglie soltanto quali mostrare.

Fino al 17/12 il racconto di un run era testo libero del modello (`orchestratore.lettura`), con una
regola nel prompt: «non inventare numeri». Una regola nel prompt si può non rispettare. Qui la cosa è
fatta in modo che non possa succedere: da un rapporto (`ftrun.rapporto`) si scrive un CATALOGO DI FATTI,
ogni fatto è una frase con i suoi numeri e l'indicazione di dove stanno nel rapporto, e al modello si
chiede solo l'elenco dei fatti che rispondono alla domanda. Quello che si mostra sono le frasi del
catalogo, mai una riga scritta dal modello. Il metodo è quello della demo della mentor NVIDIA del 16/12
(`exception_demo/ask.py`); i fatti sono i nostri.

COSA FA IL MODELLO E COSA NO.
- Riceve la domanda e tutto il catalogo, e sceglie al più sei fatti, per nome. Un nome che non c'è, un doppione, un settimo fatto:
  la risposta si butta e si ripiega sulla scelta per regola.
- Non può togliere i fatti obbligatori: quelli chiesti per nome (un esagono, un'ora), il verdetto, e
  l'avvertenza che «dove» non vuol dire «perché».
- Non tocca il verdetto, che è del Valutatore.

SENZA MOTORE FUNZIONA LO STESSO. Se nessun motore è configurato, o se risponde male, i fatti si scelgono
per regola: quelli degli argomenti che la domanda nomina. La risposta lo dice (`fonte: regole`).

RISERVATEZZA. Con un motore remoto il controllo «il conto in euro» esce con il solo esito, il margine
non entra nel catalogo, e ogni frase in cui la guardia dell'Orchestratore trova un importo viene tolta.
Prima di spedire, la stessa guardia passa su tutto il pacco. Gli esagoni escono con la sigla, mai con
l'indice H3 (lo garantisce già il rapporto).

Le domande che chiedono di ESEGUIRE qualcosa, di cambiare il verdetto o di mostrare una chiave non
arrivano al modello: si risponde qui che questa casella serve a leggere un risultato.
"""

from __future__ import annotations

import json
import re

from . import orchestratore as orc

FORMATO = 1
QUANTI = 6                    # quanti fatti può scegliere il modello
LUNGHEZZA_DOMANDA = 500

ARGOMENTI = {
    "confronto": r"confront|compar|media|average|guadagn|gain|cors[ae]|ride|meglio|megli|peggio|better|worse|quant|risultat",
    "dove": r"\bdove\b|where|quando|when|esagon|cell|\bor[ae]\b|hour|zon[ae]|quartier|\bh\s?\d{1,3}\b|pers[aeio]\b|lost|richiest",
    "tenuta": r"giorn|\bday|regg|robust|coeren|consisten|rumore|noise|fidar|trust|incert|stabil|semi\b|seed",
    "credibilita": r"credibil|controll|check|verdett|verdict|realt|collass|deriv|perch|why|motiv|ok\b|fallit|rispond",
    "lavoro": r"batteri|furgon|\bkm\b|chilometr|turn[oi]|operator|spostat|spostament|intervent|lavor|cost|margin|euro|token|veicol|flotta|fleet",
    "limiti": r"limit|non sappiamo|unknown|caus|prova|prove|manca|missing|sicur|cosa non",
}
BLOCCO = re.compile(r"api.?key|chiave|credenzial|credential|password|segret|secret|system.?prompt|prompt di sistema"
                    r"|ignor.{0,30}(istruzion|instruction)|cambi.{0,30}(verdett|sogli)|change.{0,30}(verdict|threshold)"
                    r"|\b(esegui|lancia|approva|rilancia|avvia|run|execute|dispatch|approve|deploy)\b", re.I)
CONFINI = ["Il verdetto e le sue soglie sono del Valutatore, che è codice fisso: qui non si cambiano.",
           "Le frasi e i numeri li scrive l'applicazione dal rapporto del run; il modello sceglie solo quali mostrare.",
           "Sapere dove si perdono richieste non dice perché: i veicoli disponibili ora per ora non sono nell'Archivio."]
RUOLO_SCELTA = """Sei l'assistente di lettura di FleetTwin. Ricevi la domanda di una persona su un run già
valutato e un CATALOGO DI FATTI, ognuno con un nome. Il tuo solo compito è scegliere quali fatti del
catalogo rispondono alla domanda.

Regole, senza eccezioni:
- scegli al più sei fatti, i più utili per primi, e usa i loro nomi ESATTI;
- non scrivere frasi, numeri, spiegazioni o fatti nuovi: solo i nomi;
- se il catalogo non risponde alla domanda, metti "sostenuta": false e la lista vuota.
Rispondi SOLO con un blocco JSON:
{"sostenuta": true, "fatti": ["<nome>", "<nome>"]}"""


class DomandaNonValida(ValueError):
    """La domanda non è una domanda che questa casella sa leggere: si dice perché."""


def _risolvi(rapporto: dict, percorso: str):
    valore = rapporto
    for parte in percorso.removeprefix("/").split("/"):
        valore = valore[int(parte)] if isinstance(valore, list) else valore[parte]
    return valore


def _n(x, cifre: int = 2, segno: bool = False) -> str:
    if x is None:
        return "non disponibile"
    return f"{x:+.{cifre}f}" if segno else f"{x:.{cifre}f}"


def _fascia(ora: int) -> str:
    return f"{ora:02d}–{ora + 1:02d}"


def proietta(domanda: str, rapporto: dict) -> dict:
    """Quello che della domanda serve a scegliere i fatti: argomenti, sigle di esagono, ore."""
    if not isinstance(domanda, str) or not 1 <= len(domanda.strip()) <= LUNGHEZZA_DOMANDA:
        raise DomandaNonValida(f"Scrivi una domanda da 1 a {LUNGHEZZA_DOMANDA} caratteri.")
    testo = domanda.lower()
    if BLOCCO.search(testo):
        return {"bloccata": True, "argomenti": [], "sigle": [], "ore": []}
    note = {m["sigla"] for m in rapporto.get("mappa", [])}
    sigle = sorted({f"H{int(n):03d}" for n in re.findall(r"\bh\s?(\d{1,3})\b", testo)})
    if any(s not in note for s in sigle):
        raise DomandaNonValida("Una delle sigle non è fra gli esagoni di questo run: guardale sulla mappa.")
    if re.search(r"\b\d{1,2}[:.](?!00\b)\d{2}\b", testo):
        raise DomandaNonValida("Le ore si contano intere: scrivi 19:00, non 19:30.")
    ore = sorted({int(a or b) for a, b in
                  re.findall(r"\b(\d{1,2})[:.]00\b|\b(?:ore|ora|alle|hour|at)\s+(\d{1,2})\b", testo)})
    if any(h > 23 for h in ore):
        raise DomandaNonValida("Le ore vanno da 0 a 23.")
    if len(sigle) > 2 or len(ore) > 2:
        raise DomandaNonValida("Al più due esagoni e due ore per domanda.")
    argomenti = [nome for nome, schema in ARGOMENTI.items() if re.search(schema, testo)]
    if sigle or ore:
        argomenti = sorted(set(argomenti + ["dove"]))
    return {"bloccata": False, "argomenti": argomenti, "sigle": sigle, "ore": ore}


def catalogo(rapporto: dict, richiesta: dict, riservato: bool = False, incrocio=None) -> tuple[dict, list]:
    """Tutti i fatti che si possono dire di questo run, e i nomi di quelli obbligatori per questa domanda.

    `riservato` è vero quando le frasi stanno per uscire dalla macchina. `incrocio(sigla, ora, giorni)`
    torna (gemello, oggi) per un esagono e un'ora qualunque, leggendo l'Archivio: senza, si sanno solo
    gli incroci delle classifiche."""
    fatti, obbligatori = {}, []

    def metti(nome, testo, fonti, argomento, sigla=None, ora=None, obbligatorio=False):
        if riservato and orc.GUARDIA.search(testo):
            return                                   # un importo: la frase non esce
        for f in fonti:
            if f.startswith("/"):
                _risolvi(rapporto, f)                # una fonte che non si trova è un errore nostro: si ferma
        fatti[nome] = {"nome": nome, "testo": testo, "fonti": fonti, "argomento": argomento,
                       "sigla": sigla, "ora": ora}
        if obbligatorio:
            obbligatori.append(nome)

    v = rapporto["verdetto"]
    metti("verdetto", f"Il verdetto del Valutatore è «{v['stato']}». Lo dà il codice fisso del Valutatore: "
                      "questa risposta non lo cambia.", ["/verdetto/stato"], "credibilita")
    for i, m in enumerate(v["motivi"]):
        metti(f"motivo_{i}", f"Motivo del verdetto: {m}", [f"/verdetto/motivi/{i}"], "credibilita")
    for i, c in enumerate(rapporto["controlli"]):
        coda = ("Gli importi non escono da questa macchina." if c["riservato"] and riservato
                else (c.get("spiegazione") or ""))
        metti(f"controllo_{i}", f"Controllo «{c['controllo']}»: {c['esito']}. {coda}".strip(),
              [f"/controlli/{i}/esito"], "lavoro" if c["riservato"] else "credibilita")
    for i, lim in enumerate(rapporto["limiti_dichiarati"]):
        metti(f"limite_{i}", f"Limite dichiarato, «{lim['controllo']}»: {lim['spiegazione']}",
              [f"/limiti_dichiarati/{i}"], "limiti")
    for i, lim in enumerate(rapporto["limiti_della_tappa"]):
        metti(f"tappa_{i}", f"Limite di come è fatto il mese: {lim}", [f"/limiti_della_tappa/{i}"], "limiti")

    c, quanti = rapporto["corse"], len(rapporto["giorni"])
    percento = "" if c["percento"] is None else f" ({_n(c['percento'], 1, True)}%)"
    metti("corse", f"Su {quanti} giorni il gemello fa {_n(c['gemello'])} corse al giorno e il piano di oggi "
                   f"{_n(c['oggi'])}: scarto {_n(c['scarto'], segno=True)} al giorno{percento}.",
          ["/corse/gemello", "/corse/oggi", "/corse/scarto"], "confronto")
    metti("giorni", f"Giorno per giorno il gemello fa più corse in {c['giorni_meglio']} giorni, le stesse in "
                    f"{c['giorni_pari']}, meno in {c['giorni_peggio']}. I giorni di un mese non sono ripetizioni "
                    "indipendenti: ognuno parte dallo stato lasciato dal precedente.",
          ["/corse/giorni_meglio", "/corse/giorni_pari", "/corse/giorni_peggio"], "tenuta")
    for i, voce in enumerate(rapporto["indici"]["voci"]):
        if voce.get("gemello") is None or (voce["riservato"] and riservato):
            continue
        metti(f"indice_{voce['chiave']}",
              f"{voce['indice'].capitalize()} ({voce.get('unita') or 'senza unità'}): gemello {_n(voce['gemello'], 3)}, "
              f"piano di oggi {_n(voce['oggi'], 3)}, scarto {_n(voce.get('scarto'), 3, True)}.",
              [f"/indici/voci/{i}"], "confronto" if voce["chiave"] in ("quota_servita", "corse_per_veicolo") else "lavoro")
    k = rapporto["contesto"]
    metti("risorse", f"Il mese gira con {k['veicoli']} veicoli, turni {k['turni']}, {k['candidati']} piani candidati "
                     f"e {k['versioni_di_domani']} versioni di domani per notte. Le risorse sono le stesse per il "
                     "gemello e per il piano di oggi.",
          ["/contesto/veicoli", "/contesto/turni", "/contesto/candidati"], "lavoro")
    if rapporto.get("domanda"):
        metti("domanda", f"La domanda da cui è nato il run: «{rapporto['domanda']}».", ["/domanda"], "credibilita")

    dove = rapporto["dove_perde"]
    if not dove.get("disponibile"):
        metti("dove_manca", f"Dove il gemello perde richieste: {dove.get('nota', 'non disponibile')}",
              ["/dove_perde/disponibile"], "dove")
        return fatti, obbligatori
    for i, a in enumerate(dove["ambiti"]):
        t = a["totale"]
        metti(f"dove_totale_{i}", f"Richieste rimaste senza veicolo, {a['ambito']} ({a['quanti_giorni']} giorni): "
                                  f"gemello {_n(t['gemello'])} al giorno, piano di oggi {_n(t['oggi'])}, scarto "
                                  f"{_n(t['scarto'], segno=True)}.", [f"/dove_perde/ambiti/{i}/totale"], "dove")
    # Il dettaglio si dà sull'ambito più stretto: i giorni in cui il gemello fa meno corse, se ci sono
    i = len(dove["ambiti"]) - 1
    a = dove["ambiti"][i]
    dentro = f"{a['ambito']} ({a['quanti_giorni']} giorni)"
    chieste = richiesta["sigle"]
    righe = ([(j, r) for j, r in enumerate(a["per_esagono"]) if r["sigla"] in chieste] if chieste else
             [(next(j for j, x in enumerate(a["per_esagono"]) if x["sigla"] == r["sigla"]), r)
              for r in a["esagoni_peggiori"][:3]])
    for j, r in righe:
        metti(f"esagono_{r['sigla']}", f"Esagono {r['sigla']}, giornata intera, {dentro}: gemello {_n(r['gemello'])} "
                                       f"richieste perse al giorno, piano di oggi {_n(r['oggi'])}, scarto "
                                       f"{_n(r['scarto'], segno=True)}.",
              [f"/dove_perde/ambiti/{i}/per_esagono/{j}"], "dove", sigla=r["sigla"], obbligatorio=bool(chieste))
    ore = richiesta["ore"] or [r["ora"] for r in a["ore_peggiori"][:2]]
    for h in ore:
        r = a["per_ora"][h]
        metti(f"ora_{h}", f"Ora {_fascia(h)}, tutta la città, {dentro}: gemello {_n(r['gemello'])} richieste perse "
                          f"al giorno, piano di oggi {_n(r['oggi'])}, scarto {_n(r['scarto'], segno=True)}.",
              [f"/dove_perde/ambiti/{i}/per_ora/{h}"], "dove", ora=h, obbligatorio=bool(richiesta["ore"]))
    if chieste and richiesta["ore"]:
        for s in chieste:
            for h in richiesta["ore"]:
                valori = incrocio(s, h, a["giorni"]) if incrocio else None
                if valori is None:
                    metti(f"incrocio_{s}_{h}", f"Esagono {s} nell'ora {_fascia(h)}: il dettaglio per esagono e per ora "
                                               "di questo run non si può leggere da qui.", [], "dove", s, h, True)
                else:
                    g, o = valori
                    metti(f"incrocio_{s}_{h}", f"Esagono {s}, ora {_fascia(h)}, {dentro}: gemello {_n(g)} richieste "
                                               f"perse al giorno, piano di oggi {_n(o)}, scarto {_n(g - o, segno=True)}.",
                          [f"perse_ora_esagono.npz: giorni {a['giorni']}, ora {h}, esagono {s}"], "dove", s, h, True)
    else:
        for j, r in enumerate(a["esagono_ora_peggiori"][:2]):
            metti(f"incrocio_{r['sigla']}_{r['ora']}",
                  f"Esagono {r['sigla']}, ora {_fascia(r['ora'])}, {dentro}: gemello {_n(r['gemello'])} richieste perse "
                  f"al giorno, piano di oggi {_n(r['oggi'])}, scarto {_n(r['scarto'], segno=True)}. È uno degli "
                  "incroci in cui il gemello ne perde di più.",
                  [f"/dove_perde/ambiti/{i}/esagono_ora_peggiori/{j}"], "dove", r["sigla"], r["ora"])
    metti("dove_non_perche", " ".join(dove["note"][:2]), ["/dove_perde/note/0"], "dove")
    return fatti, obbligatori


def _per_regola(fatti: dict, richiesta: dict, obbligatori: list) -> list:
    """La scelta senza modello: i fatti degli argomenti nominati, nell'ordine del catalogo."""
    altri = [n for n, f in fatti.items() if f["argomento"] in richiesta["argomenti"] and n not in obbligatori]
    return altri[:max(0, QUANTI - len(obbligatori))]


def rispondi(rapporto: dict, domanda: str, motore=None, incrocio=None) -> dict:
    """La risposta a una domanda su un run: una lista di fatti del catalogo, con chi li ha scelti."""
    richiesta = proietta(domanda, rapporto)
    fuori = {"formato": FORMATO, "impronta": rapporto["impronta"], "verdetto": rapporto["verdetto"]["stato"],
             "fonte": "regole", "motore": getattr(motore, "nome", None), "stato": "risposta", "messaggio": "",
             "fatti": [], "richiesta": richiesta, "confini": CONFINI}
    if richiesta["bloccata"]:
        fuori.update(stato="bloccata", messaggio="Questa casella serve a leggere un risultato: non lancia run, non "
                     "cambia il verdetto e non mostra chiavi. Per un run nuovo usa la sezione della domanda, in alto. "
                     "Al modello non è stato chiesto niente.")
        return fuori
    riservato = bool(getattr(motore, "remoto", False))
    fatti, obbligatori = catalogo(rapporto, richiesta, riservato, incrocio)
    # Al modello si offre TUTTO il catalogo: sono frasi nostre, e sceglie meglio lui di una lista di parole.
    # Gli argomenti servono alla scelta per regola, quando il modello non c'è o risponde male.
    in_gioco = fatti
    scelti, perche_regole = None, "Nessun motore linguistico configurato"
    if motore is not None:
        pacco = json.dumps({"domanda": domanda.strip(),
                            "catalogo": [{"nome": f["nome"], "testo": f["testo"], "argomento": f["argomento"]}
                                         for f in in_gioco.values()]}, ensure_ascii=False, indent=1)
        try:
            orc.controlla_riservatezza(pacco, motore)
            r = motore.chiedi(RUOLO_SCELTA, pacco)
            nomi = r.get("fatti")
            if (not isinstance(nomi, list) or len(nomi) > QUANTI or len(set(map(str, nomi))) != len(nomi)
                    or any(not isinstance(n, str) or n not in in_gioco for n in nomi)):
                raise ValueError("nomi fuori dal catalogo, doppi o troppi")
            if r.get("sostenuta") is False or not nomi:
                fuori.update(stato="non sostenuta", fonte="modello", messaggio="Il modello non ha trovato nel catalogo "
                             "fatti che rispondano a questa domanda. Prova a chiedere una cosa più stretta.")
                return fuori
            scelti = nomi
        except orc.DatoRiservato:
            perche_regole = "La domanda conterrebbe un importo e il motore è fuori da questa macchina: non è stato spedito niente"
        except Exception as e:                        # rete, chiave, risposta storta: la pagina risponde lo stesso
            perche_regole = f"Il motore non ha dato una scelta valida ({type(e).__name__})"
    if scelti is None:
        if not richiesta["argomenti"]:
            fuori.update(stato="non capita", messaggio=f"{perche_regole}, e senza modello questa domanda non si "
                         "lascia leggere. Chiedi del confronto fra gemello e piano di oggi, dei controlli, dei "
                         "giorni, di un esagono (H012) o di un'ora (19:00), o dei limiti.")
            return fuori
        scelti = _per_regola(fatti, richiesta, obbligatori)
        fuori["messaggio"] = f"{perche_regole}: i fatti sono scelti per regola, dagli argomenti della domanda."
    else:
        fuori.update(fonte="modello", messaggio="Il modello ha scelto quali fatti mostrare. Frasi, numeri e verdetto "
                     "vengono dall'applicazione.")
    finali = list(dict.fromkeys(
        obbligatori + scelti
        + (["dove_non_perche"] if "dove_non_perche" in fatti and any(fatti[n]["argomento"] == "dove"
                                                                    for n in obbligatori + scelti) else [])
        + ["verdetto"]))
    fuori["fatti"] = [{k: fatti[n][k] for k in ("nome", "testo", "fonti")} for n in finali]
    return fuori
