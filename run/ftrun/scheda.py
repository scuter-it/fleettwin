"""Formato C · Scheda di run: lettura e controllo.

Una Scheda è un file YAML (vedi docs/formati/C-scheda.md). Qui si controlla che:
  - ci siano tutte le voci, con il tipo e i valori ammessi;
  - non ce ne siano di inventate: una chiave che il formato non conosce è un errore, non
    una voce in più che si può ignorare;
  - ogni voce corrisponda a un'impostazione reale di FleetTwin o city-mapper;
  - con il Generatore `file`, il file dello scenario esista e la specifica combaci
    con quella registrata in scenarios.json quando il file è stato prodotto.

Uso:  python -m ftrun.scheda esempi/scheda_prova.yaml
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

FORMATO = 1
MODALITA = ("realistica", "strategica")
GENERATORI = ("file", "pytorch")
LAYOUT = ("osservato",)
# Parametri che FleetTwin ha già (config.py) e che la Scheda può impostare; null = valore di FleetTwin.
GUASTI = {"sul_posto": "p_fault_onsite", "officina": "p_fault_workshop", "incidente": "p_fault_incident"}
TEMPI = {"velocita_furgone_kmh": "van_speed_kmh", "cambio_batteria_s": "swap_seconds",
         "riparazione_sul_posto_s": "repair_onsite_seconds", "carico_s": "pickup_seconds",
         "scarico_s": "drop_seconds", "ricarica_deposito_s": "reload_seconds",
         "officina_ore": "workshop_repair_hours"}
PIANO_DI_OGGI = {"cambio_batteria_obbligatorio_permille": "swap_mandatory_permille",
                 "cambio_batteria_opportunistico_permille": "swap_opportunistic_permille",
                 "raggio_opportunistico_m": "opportunistic_radius_m",
                 "ore_fermo_per_spostamento": "relocate_idle_hours",     # numero, oppure "mai"
                 "destinazione_spostamento": "relocation_target",        # "centro" | "domanda" | "zone_bonus"
                 "raggio_coppia_m": "pair_radius_m", "penalita_classe_m": "class_penalty_m",
                 "spostamenti_massimi_per_turno": "max_relocations_per_shift"}   # tetto per turno (S3)
MAI_SPOSTARE_ORE = 100_000.0                                             # "mai": fermo da 11 anni
# Pesi del gemello sullo stato lasciato a fine giornata (mese.stato_lasciato); null o 0 = non conta.
# punteggio = metrica attesa + peso_batteria × batteria media (0–1) + peso_dispersione × esagoni
#             occupati / esagoni iniziali − peso_spenti × quota di veicoli sotto la soglia di noleggio
#             (`peso_spenti` è una penale: si sottrae, e con peso 1 un veicolo spento costa quanto la
#              quota di servizio che si porta via)
STATO_LASCIATO = ("peso_batteria", "peso_dispersione", "peso_spenti")
METRICHE = ("service", "turnover", "moved", "margin")
MOTORI = ("torch", "reference")
# Come il motore a lotti fa girare un passo. Danno tutte e tre gli stessi numeri, bit per bit (i test dei due
# motori lo verificano su ognuna): cambia solo quanto la GPU sta ferma ad aspettare il portatile.
#   early  · il ciclo della v0.1: a ogni giro dei lavori dell'operatore chiede all'host se ha finito
#   masked · niente domande all'host: i lavori girano sempre il massimo numero di volte, le righe senza
#            lavoro restano com'erano
#   graph  · solo su CUDA: il passo "masked" si cattura una volta come grafo per tipo di passo e si rigioca
# Assente = `early`, cioe' quello che la catena ha sempre usato finora.
MODALITA_MOTORE = ("early", "masked", "graph")
PASSI = (300, 900)
AREE = ("observed", "all")
# Chiavi della specifica di scenario di city-mapper (scm/behavior/scenario.py).
SPEC_CITYMAPPER = ("month", "rain", "precip_mm", "temp_max_c", "holiday", "strike", "rail_strike",
                   "demand_scale", "service_area", "bonus", "esagoni_chiusi", "observed_geography",
                   "day_factor_sd", "day_factor_seed")
# Vuoto dal 4/12/2026: `esagoni_chiusi` è applicato davvero da city-mapper c85f8f2.
SPEC_NON_APPLICATE = ()
# Le voci ammesse, blocco per blocco e livello per livello. Senza questo elenco una chiave che non
# esiste — un refuso, o una manopola che un modello linguistico si immagina scrivendo la bozza —
# passava in silenzio: il controllo guardava solo le voci che conosceva, il run girava ignorandola
# e il risultato sembrava rispondere a una domanda a cui nessuno aveva risposto. Meglio fermarsi
# subito e dire quale voce non si capisce.
# `domanda` (dal 15/12) è legittima: non è un'impostazione, è la domanda a parole da cui la Scheda
# è nata, e l'Orchestratore la scrive apposta perché viaggi fino all'Archivio.
# Qui dentro NON ci sono i blocchi che hanno già il loro elenco di chiavi poco sopra e il loro
# controllo più in basso: `mondo.scenario` (SPEC_CITYMAPPER), `flotta.guasti_per_corsa` (GUASTI),
# `operatore.tempi` (TEMPI), `candidati.piano_di_oggi` (PIANO_DI_OGGI) e `mese.stato_lasciato`
# (STATO_LASCIATO). Dentro `mondo.scenario`, poi, ci sono blocchi a chiavi libere per forza —
# `bonus` ha un esagono per chiave, `service_area` può essere una lista di esagoni — e quelli non
# si irrigidiscono: si scende solo fino al primo livello dello scenario, che è già controllato.
VOCI_DEL_FORMATO = {
    (): ("formato", "nome", "descrizione", "domanda", "modalita", "mondo", "flotta", "operatore",
         "candidati", "vincoli", "obiettivo", "esecuzione", "mese"),
    ("mondo",): ("generatore", "modello_citta", "scenario", "giornate", "anelli_a_piedi",
                 "probabilita_a_piedi"),
    ("mondo", "giornate"): ("numero", "giorno_settimana", "giorni_di_fila", "rumore_fleettwin",
                            "prima_data", "giornate_come_scenari"),
    ("flotta",): ("veicoli", "consumo_permille_km", "soglia_noleggio_permille", "guasti_per_corsa"),
    ("operatore",): ("turni", "giorni_lavorati", "batterie_furgone", "operatori", "tempi"),
    ("candidati",): ("piani", "layout", "piano_di_oggi"),
    ("vincoli",): ("flotta_totale", "max_per_esagono", "task_per_turno", "area_servizio",
                   "spostamenti_notturni_massimi"),
    ("obiettivo",): ("metrica", "economia", "traguardo"),
    ("obiettivo", "economia"): ("ricavo_per_corsa", "costo_ora_turno", "costo_km_furgone"),
    ("mese",): ("giorni", "versioni_di_domani", "seme_notte", "seme_giornata_vera",
                "stato_iniziale", "stato_lasciato"),
    ("esecuzione",): ("motore", "dispositivo", "modalita_motore", "passo_secondi", "seme",
                      "per_esagono"),
}
# Accettate da city-mapper ma non ancora esposte qui: `features` (sovrascrive le
# caratteristiche di un esagono) e `world` (trasferimento a un'altra città).


def percorso_riferimento(x: str | Path) -> Path:
    """Un percorso che comincia con `riferimenti/` si legge dove i riferimenti stanno davvero.

    A casa è la cartella del repo; su Leonardo è il pacchetto effimero copiato sul nodo, e
    `FTRUN_RIFERIMENTI` dice dov'è (il file milano.yaml: la cartella è la sua). Senza questa
    traduzione una Scheda che cita `riferimenti/layout/netta.npz` è valida a casa e non valida
    sul cluster, pur essendo lo stesso identico file — ed è quello che il 15/12 ha fermato il
    mese con i layout nel giro totale.

    Tutto il resto (percorsi assoluti, `~`, percorsi relativi ad altro) non si tocca.
    """
    p = Path(x).expanduser()
    if p.is_absolute() or not p.parts or p.parts[0] != "riferimenti":
        return p
    rif = Path(os.environ.get("FTRUN_RIFERIMENTI")
               or Path(__file__).resolve().parents[1] / "riferimenti" / "milano.yaml")
    return rif.parent.joinpath(*p.parts[1:])


class SchedaNonValida(ValueError):
    """La Scheda ha uno o più errori; il messaggio li elenca tutti."""


@dataclass
class Scheda:
    """La Scheda letta e controllata. `dati` è il contenuto YAML così com'è."""

    percorso: Path
    dati: dict
    avvisi: list = field(default_factory=list)

    @property
    def nome(self) -> str:
        return self.dati["nome"]

    def __getitem__(self, chiave):
        return self.dati[chiave]


def _nomi_piani_griglia() -> set:
    from fleettwin.plans import plan_grid
    return {p.name for p in plan_grid()}


def _voci_fuori_formato(d: dict, errori: list) -> None:
    """Segnala le voci che non fanno parte del formato C, blocco per blocco.

    Un blocco che manca o che è `null` si salta: a dirlo è il controllo di quel blocco, qui si
    guarda soltanto se chi ha scritto la Scheda ha usato nomi che il formato non conosce.
    """
    for percorso, ammesse in VOCI_DEL_FORMATO.items():
        blocco = d
        for passo in percorso:
            blocco = blocco.get(passo) if isinstance(blocco, dict) else None
        if not isinstance(blocco, dict):
            continue
        dove = "".join(f"{p}." for p in percorso)
        for k in blocco:
            if k not in ammesse:
                errori.append(f"{dove}{k!r}: non è una voce del formato C "
                              f"(qui si scrivono {list(ammesse)})")


def _controlla(d: dict, errori: list, avvisi: list) -> None:
    def chiedi(blocco, chiave, tipi, ammessi=None, obbligatorio=True):
        if chiave not in blocco:
            if obbligatorio:
                errori.append(f"manca la voce {chiave!r}")
            return None
        v = blocco[chiave]
        if not isinstance(v, tipi) or isinstance(v, bool) and bool not in (tipi if isinstance(tipi, tuple) else (tipi,)):
            errori.append(f"{chiave!r}: tipo non valido ({type(v).__name__})")
            return None
        if ammessi is not None and v not in ammessi:
            errori.append(f"{chiave!r}: {v!r} non è tra {list(ammessi)}")
        return v

    _voci_fuori_formato(d, errori)
    if chiedi(d, "formato", int) != FORMATO:
        errori.append(f"'formato' deve essere {FORMATO}")
    nome = chiedi(d, "nome", str)
    if nome and not nome.replace("_", "").replace("-", "").isalnum():
        errori.append("'nome': solo lettere, cifre, '_' e '-' (diventa un nome di cartella)")
    chiedi(d, "descrizione", str, obbligatorio=False)
    modalita = chiedi(d, "modalita", str, MODALITA)
    if modalita == "strategica":
        avvisi.append("modalità strategica: accettata ma in v1 non cambia nulla (Passo 3)")

    for blocco in ("mondo", "flotta", "operatore", "candidati", "vincoli", "obiettivo", "esecuzione"):
        if not isinstance(d.get(blocco), dict):
            errori.append(f"manca il blocco {blocco!r}")
    if errori:
        return

    # mondo
    m = d["mondo"]
    gen = chiedi(m, "generatore", str, GENERATORI)
    chiedi(m, "modello_citta", str)
    spec = m.get("scenario")
    if not isinstance(spec, dict):
        errori.append("'mondo.scenario' deve essere un blocco")
    else:
        for k in spec:
            if k == "nome_file":
                continue
            if k in SPEC_NON_APPLICATE:
                avvisi.append(f"mondo.scenario.{k}: non ancora applicato (Passo 1)")
            elif k not in SPEC_CITYMAPPER:
                errori.append(f"mondo.scenario.{k!r}: non è una chiave di city-mapper {SPEC_CITYMAPPER}")
        if gen == "file" and "nome_file" not in spec:
            errori.append("con generatore 'file' serve 'mondo.scenario.nome_file'")
        if gen == "pytorch":
            avvisi.append("generatore 'pytorch': non ancora disponibile (Passo 1); lo script userà 'file'")
        if "month" in spec and not (isinstance(spec["month"], int) and 1 <= spec["month"] <= 12):
            errori.append("mondo.scenario.month: intero 1–12")
    g = m.get("giornate")
    if not isinstance(g, dict):
        errori.append("'mondo.giornate' deve essere un blocco")
    else:
        n = chiedi(g, "numero", int)
        if n is not None and n < 1:
            errori.append("mondo.giornate.numero ≥ 1")
        w = chiedi(g, "giorno_settimana", int)
        if w is not None and not 0 <= w <= 6:
            errori.append("mondo.giornate.giorno_settimana: 0 (lunedì) – 6 (domenica)")
        f = chiedi(g, "giorni_di_fila", int)
        if f is not None and f < 1:
            errori.append("mondo.giornate.giorni_di_fila ≥ 1")
        if f and f > 1:
            avvisi.append("giorni_di_fila > 1: oggi ripete lo stesso tipo di giorno (vedi 'Un mese vero')")
        r = chiedi(g, "rumore_fleettwin", bool)
        if r:
            avvisi.append("rumore_fleettwin: acceso (±30% sulla domanda e un evento serale, come FleetTwin oggi)")
        pd = g.get("prima_data")                 # facoltativo: usa l'asse dei giorni del file (una data vera per giorno)
        if pd is not None:
            if not isinstance(pd, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", pd):
                errori.append("mondo.giornate.prima_data: data AAAA-MM-GG oppure null")
            else:
                avvisi.append(f"mondo.giornate.prima_data = {pd}: ogni giorno usa la domanda della sua data "
                              "(lam_days del file); le varianti ±30% e l'evento serale di FleetTwin si spengono")
            if g.get("rumore_fleettwin"):
                avvisi.append("rumore_fleettwin con prima_data: FleetTwin lo spegne da solo (la variabilità "
                              "viene dalle date)")
        gs = g.get("giornate_come_scenari")   # facoltativo: ogni scenario è una giornata vera diversa
        if gs is not None:
            if not isinstance(gs, int) or isinstance(gs, bool) or gs < 1:
                errori.append("mondo.giornate.giornate_come_scenari: intero ≥ 1 oppure null")
            elif pd is None:
                errori.append("mondo.giornate.giornate_come_scenari richiede mondo.giornate.prima_data: "
                              "le giornate vere vengono dall'asse dei giorni del file")
            else:
                avvisi.append(f"giornate_come_scenari = {gs}: ogni scenario vive una giornata vera diversa, "
                              f"a partire da {pd}; lo scenario m vive la giornata m % {gs}. Le {gs} giornate "
                              "devono essere tutte dello stesso tipo (feriale o festivo)")

    ap_ = m.get("anelli_a_piedi")                       # facoltativo: 0 = stesso esagono (FleetTwin oggi), 1 = anche i sei accanto
    if ap_ is not None and ap_ not in (0, 1):
        errori.append("mondo.anelli_a_piedi: 0 oppure 1")
    if ap_ == 1:
        avvisi.append("mondo.anelli_a_piedi = 1: una richiesta può prendere un veicolo nell'esagono accanto "
                      "(le corone a piedi di FleetTwin: ftrun/richiede.py dice cosa serve)")
    pp = m.get("probabilita_a_piedi")                  # facoltativo, con anelli_a_piedi 1: quota di clienti che cammina (1 = tutti)
    if pp is not None:
        if not isinstance(pp, (int, float)) or isinstance(pp, bool) or not 0 <= pp <= 1:
            errori.append("mondo.probabilita_a_piedi: numero tra 0 e 1")
        elif ap_ != 1:
            errori.append("mondo.probabilita_a_piedi: ha senso solo con anelli_a_piedi 1")

    # flotta
    fl = d["flotta"]
    v = chiedi(fl, "veicoli", int)
    if v is not None and v < 1:
        errori.append("flotta.veicoli ≥ 1")
    c = chiedi(fl, "consumo_permille_km", (int, float))
    if c is not None and c <= 0:
        errori.append("flotta.consumo_permille_km > 0")
    s = chiedi(fl, "soglia_noleggio_permille", int)
    if s is not None and not 0 <= s <= 1000:
        errori.append("flotta.soglia_noleggio_permille: 0–1000")
    gu = fl.get("guasti_per_corsa")                     # facoltativo: null = probabilità di FleetTwin
    if gu is not None:
        if not isinstance(gu, dict) or set(gu) - set(GUASTI):
            errori.append(f"flotta.guasti_per_corsa: blocco con chiavi tra {list(GUASTI)} oppure null")
        else:
            for k, v in gu.items():
                if v is not None and not (isinstance(v, (int, float)) and 0 <= v <= 1):
                    errori.append(f"flotta.guasti_per_corsa.{k}: probabilità 0–1 oppure null")

    # operatore
    op = d["operatore"]
    turni = chiedi(op, "turni", list)
    if turni is not None:
        if not turni:
            errori.append("operatore.turni: almeno un turno")
        for t in turni:
            ok = (isinstance(t, list) and len(t) == 2 and all(isinstance(x, (int, float)) for x in t)
                  and 0 <= t[0] < 24 and 0 < t[1] <= 24)
            if not ok:
                errori.append(f"operatore.turni: {t!r} non è [ora_inizio 0–23, ore 1–24]")
    gl = op.get("giorni_lavorati")      # facoltativo: giorni della settimana con turno, 0 lunedì … 6 domenica
    if gl is not None:
        if (not isinstance(gl, list) or not gl or len(set(gl)) != len(gl)
                or any(not isinstance(d, int) or isinstance(d, bool) or not 0 <= d <= 6 for d in gl)):
            errori.append("operatore.giorni_lavorati: lista di giorni distinti 0 (lunedì) – 6 (domenica), "
                          "oppure null per lavorare tutti i giorni")
        else:
            nomi = ["lun", "mar", "mer", "gio", "ven", "sab", "dom"]
            avvisi.append(f"operatore.giorni_lavorati = {', '.join(nomi[d] for d in sorted(gl))}: negli altri "
                          "giorni non c'è turno, nessuno interviene e la flotta si consuma. Milano: lun–ven "
                          "fino al 30/11/2026, lun–sab dal 1/12")
    b = chiedi(op, "batterie_furgone", int)
    if b is not None and b < 1:
        errori.append("operatore.batterie_furgone ≥ 1")
    o = chiedi(op, "operatori", int)
    if o is not None and o != 1:
        errori.append("operatore.operatori: oggi il Simulatore ha 1 operatore fisso (altri valori: Passo 3)")
    te = op.get("tempi")                                # facoltativo: null = tempi segnaposto di FleetTwin
    if te is not None:
        if not isinstance(te, dict) or set(te) - set(TEMPI):
            errori.append(f"operatore.tempi: blocco con chiavi tra {list(TEMPI)} oppure null")
        else:
            for k, v in te.items():
                if v is not None and not (isinstance(v, (int, float)) and v > 0):
                    errori.append(f"operatore.tempi.{k}: numero > 0 oppure null")
            if all(v is None for v in te.values()):
                avvisi.append("operatore.tempi: tutti null, restano i tempi segnaposto di FleetTwin (ipotesi non calibrata)")

    # candidati
    ca = d["candidati"]
    piani = ca.get("piani")
    if piani in ("baseline", "griglia36"):
        pass
    elif isinstance(piani, list) and piani and all(isinstance(p, str) for p in piani):
        sconosciuti = set(piani) - _nomi_piani_griglia() - {"baseline"}
        if sconosciuti:
            errori.append(f"candidati.piani: nomi non nella griglia di FleetTwin: {sorted(sconosciuti)}")
    else:
        errori.append("candidati.piani: 'baseline', 'griglia36' o lista di nomi della griglia")
    lay = ca.get("layout")
    if lay == "osservato":
        pass
    elif isinstance(lay, list) and lay and all(isinstance(x, str) for x in lay):
        mancanti = [x for x in lay if not percorso_riferimento(x).exists()]
        if mancanti:
            errori.append(f"candidati.layout: file non trovati: {mancanti}")
        # Un layout è una disposizione di QUELLA flotta: con un altro numero di veicoli il mese cadeva
        # due secondi dopo il lancio, con una traccia («stato: manca 'cell' o non ha 300 veicoli»).
        veicoli = d["flotta"].get("veicoli") if isinstance(d.get("flotta"), dict) else None
        for x in lay:
            n = _veicoli_del_layout(percorso_riferimento(x))
            if n is not None and isinstance(veicoli, int) and n != veicoli:
                errori.append(f"candidati.layout: {Path(x).name} dispone {n} veicoli, la Scheda ne chiede "
                              f"{veicoli}. Un layout vale per la flotta con cui è stato costruito: rifallo "
                              "per questa flotta (`python -m ftrun.layout`) oppure usa `layout: osservato`, "
                              "che non legge nessun file")
        avvisi.append(f"candidati.layout: {len(lay)} layout come candidati (ognuno con il piano di oggi); "
                      "solo nel mese vero, un lancio per layout")
    else:
        errori.append("candidati.layout: 'osservato' oppure una lista di file stato_flotta.npz (formato F)")
    po = ca.get("piano_di_oggi")                        # facoltativo: null = baseline di FleetTwin
    if po is not None:
        if not isinstance(po, dict) or set(po) - set(PIANO_DI_OGGI):
            errori.append(f"candidati.piano_di_oggi: blocco con chiavi tra {list(PIANO_DI_OGGI)} oppure null")
        else:
            for k, v in po.items():
                if v is None:
                    continue
                if k == "destinazione_spostamento":
                    if v not in ("centro", "domanda", "zone_bonus"):
                        errori.append("candidati.piano_di_oggi.destinazione_spostamento: "
                                      "'centro', 'domanda' o 'zone_bonus'")
                elif k == "ore_fermo_per_spostamento":
                    if v != "mai" and not (isinstance(v, (int, float)) and v > 0):
                        errori.append("candidati.piano_di_oggi.ore_fermo_per_spostamento: ore > 0, 'mai' oppure null")
                elif not (isinstance(v, (int, float)) and v >= 0):
                    errori.append(f"candidati.piano_di_oggi.{k}: numero ≥ 0 oppure null")
            if any(v is not None for v in po.values()):
                avvisi.append("candidati.piano_di_oggi: il piano di oggi NON è il baseline di FleetTwin "
                              "(il Valutatore confronta con questo)")

    # vincoli
    vi = d["vincoli"]
    for k in ("flotta_totale", "max_per_esagono", "task_per_turno"):
        if k not in vi:
            errori.append(f"manca 'vincoli.{k}' (null se non deciso)")
        elif vi[k] is not None and not (isinstance(vi[k], (int, float)) and vi[k] > 0):
            errori.append(f"vincoli.{k}: numero > 0 oppure null")
    area = chiedi(vi, "area_servizio", str, AREE)
    if area and isinstance(spec, dict) and spec.get("service_area", "observed") != area:
        errori.append("vincoli.area_servizio deve coincidere con mondo.scenario.service_area")
    tetto = vi.get("spostamenti_notturni_massimi")
    if tetto is not None and not (isinstance(tetto, int) and tetto > 0):
        errori.append("vincoli.spostamenti_notturni_massimi: numero intero > 0, oppure assente/null "
                      "(assente = il layout si applica intero, cioè il limite superiore)")
    if any(vi.get(k) is not None for k in ("flotta_totale", "max_per_esagono", "task_per_turno")):
        avvisi.append("vincoli: oggi il Simulatore non li applica (Passo 3)")

    # obiettivo
    ob = d["obiettivo"]
    metrica = chiedi(ob, "metrica", str, METRICHE)
    ec = ob.get("economia")
    if not isinstance(ec, dict):
        errori.append("'obiettivo.economia' deve essere un blocco (valori null se non decisi)")
    else:
        for k in ("ricavo_per_corsa", "costo_ora_turno", "costo_km_furgone"):
            if k not in ec:
                errori.append(f"manca 'obiettivo.economia.{k}' (null se non deciso)")
            elif ec[k] is not None and not (isinstance(ec[k], (int, float)) and ec[k] >= 0):
                errori.append(f"obiettivo.economia.{k}: numero ≥ 0 oppure null")
        # DUE CONTABILITA' IN EURO, e non danno lo stesso numero. Riempire questo blocco
        # accende quella di FleetTwin, che e' lineare: ricavo meno (ore di turno x costo
        # orario + km x costo al km). Il verdetto del Valutatore usa invece il contratto
        # vero, a gradini: ricavo meno min(tetto, canone + eccedenza di token) meno il
        # rischio rimozioni. Finche' nessuno accende l'interruttore la trappola e' latente
        # — oggi e' null in tutte le Schede — ma acceso l'Archivio e il verdetto portano
        # due cifre diverse per lo stesso run, e nessuna delle due dice di esserlo.
        if isinstance(ec, dict) and ec.get("ricavo_per_corsa") is not None:
            avvisi.append(
                "obiettivo.economia: le colonne in euro dell'Archivio le scrive FleetTwin con un conto "
                "LINEARE (ore di turno e km), mentre il verdetto del Valutatore usa il contratto vero, "
                "a gradini (canone, tetto, eccedenza di token, rischio rimozioni). Per lo stesso run "
                "sono due cifre diverse: quella da guardare e' il verdetto.")
        if metrica == "margin" and ec.get("ricavo_per_corsa") is None:
            errori.append("obiettivo.metrica 'margin' richiede economia.ricavo_per_corsa")
        dati_eco = [ec.get(k) for k in ("ricavo_per_corsa", "costo_ora_turno", "costo_km_furgone")]
        if any(x is not None for x in dati_eco) and any(x is None for x in dati_eco):
            avvisi.append("economia: valori in parte null; FleetTwin tratta i null come 0")
    if "traguardo" not in ob:
        errori.append("manca 'obiettivo.traguardo' (null se non usato)")
    elif ob["traguardo"] is not None:
        avvisi.append("obiettivo.traguardo: non ancora applicato (proposta del 4/12)")

    # mese (facoltativo): "Un mese vero, deciso notte per notte"
    me = d.get("mese")
    if me is not None:
        if not isinstance(me, dict):
            errori.append("'mese' deve essere un blocco")
        else:
            for k in ("giorni", "versioni_di_domani", "seme_notte", "seme_giornata_vera"):
                v = chiedi(me, k, int)
                if v is not None and v < (1 if k in ("giorni", "versioni_di_domani") else 0):
                    errori.append(f"mese.{k}: valore troppo piccolo")
            if me.get("stato_iniziale") is not None and not isinstance(me["stato_iniziale"], str):
                errori.append("mese.stato_iniziale: percorso di un file stato_flotta.npz oppure null")
            sl = me.get("stato_lasciato")                # facoltativo: pesi sullo stato di fine giornata
            if sl is not None:
                if not isinstance(sl, dict) or set(sl) - set(STATO_LASCIATO):
                    errori.append(f"mese.stato_lasciato: blocco con chiavi tra {list(STATO_LASCIATO)} oppure null")
                else:
                    for k, v in sl.items():
                        if v is not None and not (isinstance(v, (int, float)) and v >= 0):
                            errori.append(f"mese.stato_lasciato.{k}: numero ≥ 0 oppure null")
                    if any(v for v in sl.values()):
                        avvisi.append("mese.stato_lasciato: il gemello sceglie anche in base allo stato che lascia "
                                      "(batteria, dispersione), non solo al risultato di domani")
            if isinstance(d.get("mondo"), dict) and isinstance(d["mondo"].get("giornate"), dict) \
                    and d["mondo"]["giornate"].get("giorni_di_fila", 1) != 1:
                errori.append("mese: mondo.giornate.giorni_di_fila deve essere 1 (i giorni di fila li fa il mese)")
            per_data = isinstance(d.get("mondo"), dict) and (d["mondo"].get("giornate") or {}).get("prima_data")
            avvisi.append("mese (tappa 2): ogni giorno usa la domanda della sua data; nessuno spostamento notturno"
                          if per_data else
                          "mese (tappa 1): giornate dello stesso tipo, candidati = piani, nessuno spostamento notturno")

    # esecuzione
    ex = d["esecuzione"]
    chiedi(ex, "motore", str, MOTORI)
    dispositivo = chiedi(ex, "dispositivo", str)
    # `modalita_motore`, non `modalita`: quella in cima alla Scheda è realistica/strategica, un'altra cosa.
    modo = chiedi(ex, "modalita_motore", str, MODALITA_MOTORE, obbligatorio=False)
    if modo == "graph" and dispositivo and not str(dispositivo).startswith("cuda"):
        errori.append("esecuzione.modalita_motore 'graph': vuole una GPU (esecuzione.dispositivo 'cuda')")
    chiedi(ex, "passo_secondi", int, PASSI)
    chiedi(ex, "seme", int)
    chiedi(ex, "per_esagono", bool)
    if ex.get("motore") == "reference" and ex.get("per_esagono"):
        avvisi.append("motore 'reference': non restituisce i dati per esagono, esagoni.csv mancherà")


def _veicoli_del_layout(percorso: Path) -> int | None:
    """Quanti veicoli dispone un file di layout (formato F), o None se non si riesce a leggere."""
    try:
        import numpy as np
        with np.load(percorso) as z:
            return int(z["cell"].shape[0])
    except Exception:
        return None


def date_del_file(percorso) -> list | None:
    """Le date dell'asse dei giorni di un file di scenario (`day_dates`), o None se il file non ce l'ha.

    Dal file legge SOLO `day_dates`. Prima apriva tutto, cioè anche un anno di domanda per esagono
    (`lam_days`), e il mese chiama questa funzione due volte per ogni giorno: sessanta letture
    dell'anno intero per avere trenta date. Il risultato è lo stesso."""
    import zipfile
    from fleettwin.npz import parse_npy
    with zipfile.ZipFile(Path(percorso).expanduser()) as zf:
        nomi = set(zf.namelist())
        if "day_dates.npy" not in nomi or "lam_days.npy" not in nomi:
            return None
        return [str(x) for x in parse_npy(zf.read("day_dates.npy"), "day_dates")]


def _controlla_file_scenario(d: dict, errori: list, avvisi: list) -> None:
    m = d["mondo"]
    if m.get("generatore") != "file":
        return
    cartella = Path(m["modello_citta"]).expanduser()
    nome = m["scenario"].get("nome_file")
    f = cartella / f"{nome}.npz"
    if not f.is_file():
        errori.append(f"file dello scenario non trovato: {f}")
        return
    prima = (m.get("giornate") or {}).get("prima_data")
    if isinstance(prima, str):
        date = date_del_file(f)
        if date is None:
            errori.append(f"{f.name}: nessun asse dei giorni (serve un file prodotto con "
                          "`scm.behavior days`, chiavi lam_days e day_dates)")
        elif prima not in date:
            errori.append(f"mondo.giornate.prima_data = {prima!r}: non è tra le {len(date)} date del file "
                          f"({date[0]} … {date[-1]})")
        else:
            # Il mese gioca una data dopo l'altra a partire da prima_data: devono esserci tutte.
            giorni = (d.get("mese") or {}).get("giorni") if isinstance(d.get("mese"), dict) else None
            restano = len(date) - date.index(prima)
            if isinstance(giorni, int) and giorni > restano:
                errori.append(f"mese.giorni = {giorni} a partire da {prima}: le date del file dei giorni finiscono "
                              f"il {date[-1]}, da lì ci sono solo {restano} giorni. Chiedi un mese di al più "
                              f"{restano} giorni, oppure un altro mese")
    registro = cartella / "scenarios.json"
    if not registro.is_file():
        avvisi.append(f"nessun scenarios.json in {cartella}: specifica non verificabile")
        return
    voci = {s["name"]: s for s in json.loads(registro.read_text())}
    if nome not in voci:
        avvisi.append(f"{nome!r} non è in scenarios.json: specifica non verificabile")
        return
    spec_prodotta = voci[nome].get("spec")
    if spec_prodotta is None:
        # scenarios.json di oggi non salva la specifica: controlliamo solo quello che riporta
        return
    for k, v in m["scenario"].items():
        if k in SPEC_CITYMAPPER and spec_prodotta.get(k) != v:
            errori.append(f"mondo.scenario.{k} = {v!r} ma il file fu prodotto con {spec_prodotta.get(k)!r}")


def leggi(percorso: str | Path, modello_citta: str | None = None) -> Scheda:
    """Legge e controlla una Scheda; solleva SchedaNonValida con tutti gli errori.

    `modello_citta` sostituisce `mondo.modello_citta` e vince sempre: è `--modello-citta`,
    che i job passano quando sanno loro dove sta il Modello. La sostituzione resta scritta
    negli avvisi e quindi in run.json.

    `FTRUN_MODELLO_CITTA` invece è un RIPIEGO, non un sostituto: vale solo quando il percorso
    scritto nella Scheda da qui non si vede. Serve alle Schede d'esempio, che puntano al
    Modello di casa e su Leonardo non lo trovano. Se invece il Modello della Scheda c'è — ed è
    il caso di ogni prova che si costruisce il suo mondo in tmp_path — vince la Scheda: così
    la stessa suite dà lo stesso esito a casa e sul cluster, che è il motivo per cui il 15/12
    sedici prove passavano qui e fallivano là.
    """
    percorso = Path(percorso)
    with open(percorso) as f:
        dati = yaml.safe_load(f)
    if not isinstance(dati, dict):
        raise SchedaNonValida(f"{percorso}: il file non è un blocco YAML")
    errori, avvisi = [], []
    da_dove = "riga di comando"
    if not modello_citta and isinstance(dati.get("mondo"), dict):
        suo = dati["mondo"].get("modello_citta")
        if not suo or not Path(str(suo)).expanduser().exists():
            # `FTRUN_MODELLO_BASE` e' la cartella del Modello, non un suo sottoinsieme: si tiene
            # l'ULTIMA parte scritta nella Scheda (`days` per il mese, `scenarios` per le Schede a
            # giornata) e si cambia solo quello che sta prima. Una sola variabile che dica il
            # sottoinsieme non puo' andare bene per tutte e due, e il 15/12 ha fatto cadere prima
            # le une e poi le altre.
            base = os.environ.get("FTRUN_MODELLO_BASE")
            fuori = (Path(base).expanduser() / Path(str(suo)).name) if (base and suo) else None
            if fuori is not None and fuori.exists():
                modello_citta = str(fuori)
                da_dove = "FTRUN_MODELLO_BASE (stessa cartella finale, altra base)"
            else:
                modello_citta = os.environ.get("FTRUN_MODELLO_CITTA") or None
                da_dove = "FTRUN_MODELLO_CITTA (il percorso della Scheda da qui non si vede)"
    if modello_citta and isinstance(dati.get("mondo"), dict):
        avvisi.append(f"mondo.modello_citta sostituito da {da_dove}: {modello_citta} "
                      f"(nella Scheda: {dati['mondo'].get('modello_citta')})")
        dati["mondo"]["modello_citta"] = modello_citta
    _controlla(dati, errori, avvisi)
    if not errori:
        _controlla_file_scenario(dati, errori, avvisi)
    if errori:
        raise SchedaNonValida(f"{percorso}: Scheda non valida\n  - " + "\n  - ".join(errori))
    return Scheda(percorso=percorso, dati=dati, avvisi=avvisi)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    esito = 0
    for p in argv:
        try:
            s = leggi(p)
        except SchedaNonValida as e:
            print(e)
            esito = 1
            continue
        print(f"{p}: Scheda valida ({s.nome})")
        for a in s.avvisi:
            print(f"  avviso: {a}")
    return esito


if __name__ == "__main__":
    sys.exit(main())
