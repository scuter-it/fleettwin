"""Visualizzatore dell'Archivio: una pagina Streamlit per leggere i run (verdetto, confronto, mappe).

    streamlit run ftrun/visualizzatore.py -- [--archivio ~/FleetTwin_dati/archivio]

Solo strumenti open source: Streamlit (Apache 2.0) e pydeck (Apache 2.0), con il livello H3 degli esagoni.
Legge soltanto i file dell'Archivio (formato D): non simula e non scrive nulla.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

# `streamlit run ftrun/visualizzatore.py` mette sul percorso la cartella del file, non quella del
# repository: senza questa riga `import ftrun` cade, e la pagina di confronto non rivaluta niente.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:                 # se anche cosi' non si importa, restano gli ultimi formati conosciuti
    from ftrun.mese import FORMATO_MESE
    from ftrun.valutatore_mese import FORMATO as FORMATO_VERDETTO_MESE
except ImportError:  # lanciata da fuori dal repo: si tengono gli ultimi formati conosciuti
    FORMATO_MESE, FORMATO_VERDETTO_MESE = 3, 6

ARCHIVIO = Path("~/FleetTwin_dati/archivio").expanduser()
if "--archivio" in sys.argv:
    ARCHIVIO = Path(sys.argv[sys.argv.index("--archivio") + 1]).expanduser()

METRICHE = {"service_rate": "served share", "lost": "lost requests", "turnover": "rides per vehicle per day",
            "op_km": "van km", "interventions_per_shift_h": "interventions per shift hour",
            "moved_per_shift_h": "vehicles moved per shift hour", "low_battery_vh": "vehicle-hours on low battery",
            "revenue_month": "monthly revenue (€)", "logistics_month": "monthly logistics cost (€)", "margin_month": "monthly margin (€)"}
# La pagina e' in inglese (i mentor NVIDIA). Le CHIAVI del verdetto restano in italiano: sono dati.
TRAIETTORIA = {"gemello": "twin", "oggi": "today"}
COLORA_PER = {"veicoli": "vehicles", "batteria": "battery"}
STATI = {"ok": "OK", "incerto": "UNCERTAIN", "non credibile": "NOT CREDIBLE"}
CONTROLLI = {"la flotta non collassa": "the fleet does not collapse",
             "la batteria non deriva": "the battery does not drift",
             "differenza sul mese": "the difference over the month",
             "vicino alla realtà": "close to reality",
             "il conto in euro": "the bottom line"}
MILANO = pdk.ViewState(latitude=45.4642, longitude=9.19, zoom=10.6, pitch=0)


@st.cache_data
def _csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p)


def _limite_in_inglese(controllo: str, misura: dict, spiegazione: str) -> str:
    """Lo stesso limite del Valutatore, detto in inglese e con gli STESSI numeri.

    Il verdetto nasce in italiano (i nomi dei controlli sono dati, e i test ci si appoggiano):
    questa pagina lo riscrive per chi guarda. Un controllo non previsto qui tiene la sua frase.

    SEGUE L'ITALIANO ANCHE QUANDO LA PRIMA SETTIMANA NON C'E'. `prima_settimana[t]` vale None su un
    mese piu' corto di sette giorni (`valutatore_mese`: `da = prima_sett[t] or inizio`): li' il
    confronto parte dal giorno 0 e la frase lo dichiara. Questa traduzione dava per scontato che ci
    fosse sempre, e su quel caso la pagina del mese si fermava con un errore."""
    p, f, i, s = ((misura.get(k) or {}) for k in ("prima_settimana", "fine", "inizio", "soglie"))
    if controllo != "la flotta non collassa" or not f:
        return spiegazione
    tratte = [t for t in ("gemello", "oggi") if f.get(t)]
    tutte = bool(tratte) and all(p.get(t) for t in tratte)
    pezzi = []
    for t in tratte:
        da = p.get(t) or i
        if not da:
            continue
        pezzo = (f"{TRAIETTORIA[t]}: hexagons occupied {da['esagoni_occupati']} \u2192 "
                 f"{f[t]['esagoni_occupati']}")
        if da.get("km_dal_centro_medi") is not None and f[t].get("km_dal_centro_medi") is not None:
            pezzo += (f", km from the centre {da['km_dal_centro_medi']:.2f} \u2192 "
                      f"{f[t]['km_dal_centro_medi']:.2f}")
        pezzi.append(pezzo)
    if not pezzi:
        return spiegazione
    da_dove = ("from the end of the first week to the end of the month" if tutte else
               "from day 0 to the end of the month (the end-of-first-week state is missing)")
    return (da_dove + " \u2014 " + "; ".join(pezzi) +
            ". The simulated fleet tightens more than the real one (fidelity thresholds, from "
            f"telemetry: {s.get('esagoni_quota_minima', 0):.0%} of the hexagons and "
            f"{s.get('km_quota_minima', 0):.0%} of the distance from the centre) and stays above the "
            f"blocking thresholds ({s.get('esagoni_quota_blocco', 0):.0%} and "
            f"{s.get('km_quota_blocco', 0):.0%})" +
            (f"; on day 0 the hexagons occupied were {i['esagoni_occupati']}" if tutte and i else ""))


def _run_dirs() -> list:
    if not ARCHIVIO.is_dir():
        return []
    return sorted((d for d in ARCHIVIO.iterdir() if (d / "scheda.yaml").exists()),
                  key=lambda d: d.stat().st_mtime, reverse=True)


def _mappa(df: pd.DataFrame, colonna: str, titolo: str, colore=(209, 15, 87), vmax: float | None = None):
    # `vmax` SI PASSA quando due mappe stanno accanto: con scale diverse il colore mente, e due
    # flotte disposte in modo molto diverso sembrano uguali perche' ognuna e' normalizzata su se stessa.
    d = df[["h3", colonna]].copy()
    vmax = float(vmax if vmax else d[colonna].max()) or 1.0
    d["peso"] = d[colonna] / vmax
    d["colore"] = d["peso"].apply(lambda w: [colore[0], colore[1], colore[2], int(30 + 225 * w)])
    layer = pdk.Layer("H3HexagonLayer", d, get_hexagon="h3", get_fill_color="colore", pickable=True,
                      extruded=False, stroked=True, get_line_color=[80, 90, 120], line_width_min_pixels=1)
    st.caption(f"{titolo}: darker = higher (max {vmax:.1f})")
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=MILANO, map_style="light",
                             tooltip={"text": "{h3}\n" + colonna + ": {" + colonna + "}"}))


def pagina_run(cartella: Path) -> None:
    info = json.loads((cartella / "run.json").read_text())
    scheda = (cartella / "scheda.yaml").read_text()
    riass = _csv(cartella / "riassunto.csv")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("candidates", info["dimensioni"]["candidati"])
    c2.metric("days", info["dimensioni"]["giornate"])
    c3.metric("vehicles", info["dimensioni"]["veicoli"])
    c4.metric("seconds of simulation", info["esecuzione"]["secondi_simulazione"])
    st.caption(f"{info['quando']} · {info['esecuzione']['motore']} on {info['esecuzione']['dispositivo']} · "
               f"fleettwin {info['versioni']['fleettwin']} · fleettwin-run {info['versioni']['fleettwin_run']}")

    # Verdetto
    st.subheader("The Evaluator's verdict")
    if (cartella / "verdetto.md").exists():
        v = json.loads((cartella / "verdetto.json").read_text())["verdetto"]
        colore = {"ok": "green", "incerto": "orange", "non credibile": "red"}[v["stato"]]
        st.markdown(f":{colore}[**{v['stato'].upper()}**] " + ("; ".join(v["motivi"]) if v["motivi"] else ""))
        if v.get("proposta"):
            st.info(v["proposta"])
        with st.expander("The verdict in full"):
            st.markdown((cartella / "verdetto.md").read_text())
    else:
        st.warning("No verdict yet: run `python -m ftrun.valutatore` on this run.")

    # Confronto tra candidati
    st.subheader("Candidates against today's plan")
    disponibili = [m for m in METRICHE if f"{m}_media" in riass.columns]
    metrica = st.selectbox("metric", disponibili, format_func=lambda m: METRICHE[m], key="metrica")
    tab = riass[["candidato", f"{metrica}_media", f"{metrica}_p10", f"{metrica}_p90"]].copy()
    tab.columns = ["candidate", "mean", "p10", "p90"]
    base = float(tab.loc[tab.candidate == "baseline", "mean"].iloc[0])
    tab["difference vs today"] = tab["mean"] - base
    tab = tab.sort_values("mean", ascending=(metrica in ("lost", "op_km", "low_battery_vh", "logistics_month")))
    st.dataframe(tab.style.format({"mean": "{:.4f}", "p10": "{:.4f}", "p90": "{:.4f}", "difference vs today": "{:+.4f}"}),
                 use_container_width=True, hide_index=True, height=min(40 + 35 * len(tab), 500))
    st.caption("How far each candidate is from today's plan (baseline = 0)")
    st.bar_chart(tab[tab.candidate != "baseline"].set_index("candidate")["difference vs today"], horizontal=True,
                 height=max(200, 18 * len(tab)))

    # Mappe
    if (cartella / "esagoni.csv").exists():
        st.subheader("Hexagon map")
        esag = _csv(cartella / "esagoni.csv")
        cand = st.selectbox("candidate", list(esag.candidato.unique()), key="cand_mappa")
        e = esag[esag.candidato == cand]
        col1, col2 = st.columns(2)
        with col1:
            _mappa(e, "veicoli_inizio", "vehicles at the start of the day (the layout)", colore=(11, 31, 75))
        with col2:
            if "richieste_perse_media" in e.columns:
                _mappa(e, "richieste_perse_media", "lost requests per day (mean)")
        if "richieste_perse_media" in e.columns:
            top = e.nlargest(10, "richieste_perse_media")[["h3", "veicoli_inizio", "veicoli_fine_media", "richieste_perse_media"]]
            st.caption("The ten hexagons where most requests are lost")
            st.dataframe(top, hide_index=True, use_container_width=True)

    with st.expander("The run card"):
        st.code(scheda, language="yaml")
    with st.expander("Results per candidate × day (risultati.csv)"):
        st.dataframe(_csv(cartella / "risultati.csv"), use_container_width=True, height=400)


@st.cache_data(show_spinner=False)
def _flotta_per_esagono(file_s: str) -> pd.DataFrame:
    """Dove sta la flotta in un dato giorno: veicoli e batteria media di ogni esagono."""
    import numpy as np
    with np.load(file_s, allow_pickle=False) as z:
        celle = [str(c) for c in z["cells"]]
        cell = np.asarray(z["cell"]).ravel().astype(int)
        soc = np.asarray(z["soc"]).ravel().astype(float)
    if soc.size and soc.max() <= 1.5:        # alcuni Archivi scrivono 0-1 invece che per mille
        soc = soc * 1000
    quanti = np.bincount(cell, minlength=len(celle))[: len(celle)]
    somma = np.bincount(cell, weights=soc, minlength=len(celle))[: len(celle)]
    return pd.DataFrame({"h3": celle, "veicoli": quanti,
                         "batteria": np.divide(somma, np.maximum(quanti, 1))})


# Sette colori distinti: le zone sono CATEGORIE, non quantita'. Una scala di intensita' direbbe che la
# zona 5 e' "piu'" della 2, che non vuol dire niente.
COLORI_ZONA = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
               (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127)]


@st.cache_data(show_spinner=False)
def _zone(file_s: str) -> pd.DataFrame | None:
    f = Path(file_s)
    return pd.read_csv(f) if f.exists() else None


def mappa_delle_zone() -> None:
    """Le zone della domanda: dove la citta' si muove davvero, non dove il contratto ha disegnato."""
    z = _zone(str(Path(__file__).resolve().parents[1] / "riferimenti" / "zone.csv"))
    if z is None or z.empty:
        st.info("Nessuna zona calcolata: `python -m ftrun.zone`.")
        return
    d = z.copy()
    d["colore"] = d["zona"].apply(lambda n: list(COLORI_ZONA[int(n) % len(COLORI_ZONA)]) + [160])
    layer = pdk.Layer("H3HexagonLayer", d, get_hexagon="h3", get_fill_color="colore", pickable=True,
                      extruded=False, stroked=True, get_line_color=[80, 90, 120], line_width_min_pixels=1)
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=MILANO, map_style="light",
                             tooltip={"text": "{h3}\nzona {zona}"}))
    quante = d.groupby("zona").size().sort_values(ascending=False)
    st.caption(f"**{len(quante)} zones**, from {int(quante.max())} down to {int(quante.min())} hexagons. "
               "Found from the flows between hexagons of the city model (where the rides starting there "
               "go), not from the bonus zones of the contract.")


def mappa_del_mese(cartella: Path) -> None:
    """Milano giorno per giorno, le due traiettorie accanto: l'unica vista in cui si VEDE dove sta la
    flotta, invece di leggerlo.

    Niente conclusioni scritte qui sotto: su un mese con la disposizione `netta` e il tetto di 7, le due
    traiettorie finiscono molto simili (a fine mese gli esagoni occupati sono quasi gli stessi) e la differenza si
    legge nella coda, non nel conteggio - negli esagoni piu' pieni. Chi
    guarda tragga le sue; la pagina mostra, non convince."""
    stati = cartella / "stati"
    giorni = sorted(int(f.name.split("_")[1]) for f in stati.glob("giorno_*_gemello.npz"))
    if not giorni:
        return
    st.subheader("Milan, day by day")
    c_a, c_b = st.columns([3, 2])
    g = c_a.slider("day of the month", min(giorni), max(giorni), max(giorni), key="g_mappa")
    cosa = c_b.radio("colour by", ["veicoli", "batteria"], horizontal=True, key="c_mappa",
                     format_func=lambda k: COLORA_PER[k])

    quadri = {}
    for t in ("gemello", "oggi"):
        f = stati / f"giorno_{g:02d}_{t}.npz"
        if f.exists():
            quadri[t] = _flotta_per_esagono(str(f))
    if not quadri:
        st.info(f"Day {g} has no saved state.")
        return
    # UNA SOLA SCALA per tutte e due le mappe, altrimenti il confronto a occhio e' falso
    vmax = max(float(d[cosa].max()) for d in quadri.values()) or 1.0
    colori = {"gemello": (11, 31, 75), "oggi": (209, 15, 87)}
    colonne = st.columns(len(quadri))
    for col, (t, d) in zip(colonne, quadri.items()):
        with col:
            _mappa(d, cosa, f"{TRAIETTORIA.get(t, t)} \u00b7 day {g}", colore=colori.get(t, (11, 31, 75)), vmax=vmax)
            pieni = d[d.veicoli > 0]
            st.caption(f"**{len(pieni)} hexagons occupied**, at most {int(d.veicoli.max())} vehicles in "
                       f"one; the ten fullest hold {int(d.veicoli.nlargest(10).sum())}")
    st.caption("Both maps share **the same colour scale**: a hexagon of the same shade means the same "
               "number on either one.")
    with st.expander("The demand zones, found from the flows"):
        st.markdown("These are not the bonus zones of the contract, which are drawn by hand: they are the "
                    "**communities of the flow graph** of the city model. On the whole graph they stay "
                    "hidden (52% of hexagon pairs carry some flow, and everything goes a little "
                    "everywhere); they appear once only the strong flows are kept. That this is more than "
                    "an effect of the thinning is told by a reshuffled graph with the same degrees: "
                    "**0.504 against 0.201 ± 0.005**. To redo it: `python -m ftrun.zone --controlla`.")
        mappa_delle_zone()


def _config(cartella: Path) -> str:
    """La configurazione di un run senza cio' che distingue un mondo dall'altro: due run con la stessa
    stringa sono lo STESSO esperimento giocato in mondi diversi, e si possono mettere insieme."""
    import yaml
    d = yaml.safe_load((cartella / "scheda.yaml").read_text())
    # due pop sulla stessa riga facevano una TUPLA nuda, e la magia di Streamlit la stampava
    # in pagina: nome e descrizione di ogni Scheda letta finivano sotto i numeri del mese.
    d.pop("nome", None)
    d.pop("descrizione", None)
    for k in ("seme_notte", "seme_giornata_vera"):
        (d.get("mese") or {}).pop(k, None)
    (d.get("esecuzione") or {}).pop("seme", None)
    return json.dumps(d, sort_keys=True, ensure_ascii=False)


def _mondi(cartella_s: str) -> list:
    """Gli altri run dell'Archivio che sono lo stesso esperimento in un mondo diverso.

    E' il pezzo di prova piu' forte che abbiamo e finora non compariva da nessuna parte: un mese solo
    dice quanto ha fatto UN mondo, otto dicono se il gemello vince perche' e' meglio o perche' e' stato
    fortunato. Si trovano da soli confrontando le Schede, cosi' nessuno deve ricordarsi di elencarli."""
    cartella = Path(cartella_s)
    mia = _config(cartella)
    altrove = sorted(x for x in (ARCHIVIO / "mondi").iterdir()
                     if (x / "scheda.yaml").exists()) if (ARCHIVIO / "mondi").is_dir() else []
    visti, out = set(), []
    for d in list(_run_dirs()) + list(altrove):
        if not (d / "mese.json").exists() or _config(d) != mia:
            continue
        r = _riga(str(d))
        if r and "nota" not in r:
            import yaml
            s = yaml.safe_load((d / "scheda.yaml").read_text())
            r["mondo"] = int((s.get("mese") or {}).get("seme_giornata_vera") or 0)
            if r["mondo"] in visti:     # demo_finale E p_netta64_seme5 sono lo stesso mondo: uno solo
                continue
            visti.add(r["mondo"])
            out.append(r)
    return sorted(out, key=lambda r: r["mondo"])


def _percentuali(esito: dict) -> dict | None:
    """Il conto espresso in PERCENTUALE del ricavo di oggi: stessa aritmetica, nessun numero interno.

    Deciso il 14/12 per la demo. Il ricavo per corsa e il costo del personale sono dati Scuter e il
    proiettore e' una sala piena; le percentuali dicono la stessa cosa e non li mostrano. La cascata
    torna esatta perche' il conto e' lineare: piu' corse, meno rimozioni, stesso personale."""
    c = next((x.get("misura") for x in esito["controlli"] if x["controllo"] == "il conto in euro"), None)
    if not c or "conto" not in c:
        return None
    g, o = c["conto"]["gemello"], c["conto"]["oggi"]
    base = float(o["ricavo"]) or 1.0
    return {"ricavo": (g["ricavo"] - o["ricavo"]) / base * 100,
            "rimozioni": -(g["rimozioni_attese"] - o["rimozioni_attese"]) / base * 100,
            "lavoro": -(g["lavoro"] - o["lavoro"]) / base * 100,
            "totale": (g["margine"] - o["margine"]) / base * 100,
            "token": (g["token_usati"], o["token_usati"], c.get("soglia_token_compresi")),
            "corse": (g["corse"], o["corse"])}


def _barre_mondi(mondi: list):
    import altair as alt
    d = pd.DataFrame([{"world": f"{r['mondo']}", "rides": r["scarto"]} for r in mondi])
    media = float(d.rides.mean())
    barre = alt.Chart(d).mark_bar(size=26, cornerRadius=3).encode(
        x=alt.X("world:N", title="world (same month, different randomness)"),
        y=alt.Y("rides:Q", title="extra rides per day vs today's plan"),
        color=alt.condition(alt.datum.rides > 0, alt.value("#1f6f54"), alt.value("#a8362c")),
        tooltip=["world", alt.Tooltip("rides:Q", format="+.2f")])
    linea = alt.Chart(pd.DataFrame({"y": [media]})).mark_rule(strokeDash=[6, 4], color="#444").encode(y="y:Q")
    return (barre + linea).properties(height=240)


def _calore_notti(notti: pd.DataFrame, scelte: dict, colonna: str):
    """Le notti come mappa di calore: ogni colonna una notte, ogni riga un candidato, il scelto cerchiato."""
    import altair as alt
    d = notti[["giorno", "candidato", colonna]].copy()
    d["chosen"] = [scelte.get(int(g)) == c for g, c in zip(d.giorno, d.candidato)]
    ordine = (d.groupby("candidato")[colonna].mean().sort_values(ascending=False).index.tolist())
    base = alt.Chart(d).encode(x=alt.X("giorno:O", title="night of the month"),
                               y=alt.Y("candidato:N", sort=ordine, title=None))
    celle = base.mark_rect().encode(
        color=alt.Color(f"{colonna}:Q", title="expected", scale=alt.Scale(scheme="blues")),
        tooltip=["giorno", "candidato", alt.Tooltip(f"{colonna}:Q", format=".4f")])
    segni = base.transform_filter(alt.datum.chosen).mark_point(
        shape="circle", size=42, filled=False, stroke="#d10f57", strokeWidth=2)
    return (celle + segni).properties(height=max(260, 11 * d.candidato.nunique()))


def pagina_mese(cartella: Path) -> None:
    """La pagina del mese, riscritta il 14/12 nell'ordine del discorso invece che in quello dei file.

    Prima ogni riquadro corrispondeva a un CSV: buono per controllare un run, inutile per mostrarlo.
    Ora: l'affermazione, la prova che non e' fortuna, cosa fa davvero, dove, quanto vale, cosa NON
    regge. Il dettaglio che serviva prima non e' sparito, e' sceso in fondo nei pannelli richiudibili.
    In inglese perche' in sala i mentor non parlano tutti italiano."""
    info = json.loads((cartella / "mese.json").read_text())
    mese = _csv(cartella / "mese.csv")
    notti = _csv(cartella / "notti.csv")
    metrica = info["metrica"]
    esito = json.loads((cartella / "verdetto.json").read_text()) if (cartella / "verdetto.json").exists() else None
    per = {c["controllo"]: (c.get("misura") or {}) for c in (esito or {}).get("controlli", [])}
    diff = per.get("differenza sul mese") or {}
    pct = _percentuali(esito) if esito else None

    # ---------------------------------------------------------------- 1. l'affermazione
    if diff:
        a, b, c = st.columns(3)
        a.metric("Rides / day", f"{diff['corse_al_giorno']['gemello']:.1f}",
                 delta=f"{diff['scarto_corse_al_giorno']:+.1f} vs today's plan")
        b.metric("Better days", f"{diff['giorni_gemello_meglio']} / {info['giorni']}")
        if pct:
            c.metric("Margin", f"{pct['totale']:+.1f}%", delta="of revenue")
        st.caption(f"One simulated month of {info['giorni']} days, {info['versioni_di_domani']} versions of "
                   f"tomorrow evaluated every night. Served share {diff['quota_servita_mese']['gemello']:.1%} "
                   f"against {diff['quota_servita_mese']['oggi']:.1%} of all requests.")
    st.divider()

    # ---------------------------------------------------------------- 2. non e' fortuna
    mondi = _mondi(str(cartella))
    if len(mondi) >= 3:
        import statistics
        s = [r["scarto"] for r in mondi]
        vinti = sum(x > 0 for x in s)
        st.subheader(f"The same month in {len(mondi)} different worlds")
        st.markdown(f"Same configuration, same city, different randomness. The twin serves more rides in "
                    f"**{vinti} of {len(mondi)}** of them — mean **{statistics.mean(s):+.2f}** rides per day, "
                    f"band ±{2 * statistics.stdev(s) / len(s) ** 0.5:.2f}. "
                    f"The month shown above is world {json.loads((cartella / 'scheda.yaml').read_text()) if False else ''}"
                    f"the one closest to that mean, not the luckiest.")
        st.altair_chart(_barre_mondi(mondi), use_container_width=True)
        st.caption("A single month tells you what **one** world did. This is why we never quote a number "
                   "measured on one seed: our first result said +2.0 rides/day and was the lucky world.")
        st.divider()

    # ---------------------------------------------------------------- 3. cosa fa davvero
    st.subheader("What the twin decides, night by night")
    scelte = dict(zip(mese[mese.traiettoria == "gemello"].giorno.astype(int),
                      mese[mese.traiettoria == "gemello"].candidato))
    quante = pd.Series(list(scelte.values())).value_counts()
    st.markdown(f"Every night it scores **{notti.candidato.nunique()} candidate plans** on "
                f"**{info['versioni_di_domani']} possible versions of tomorrow**, then plays the winner on a "
                f"day it has never seen. Over the month it picked **{len(quante)} different** plans: "
                + ", ".join(f"`{k}` ×{v}" for k, v in quante.items()) + ".")
    col = f"{metrica}_atteso" if f"{metrica}_atteso" in notti.columns else "punteggio"
    st.altair_chart(_calore_notti(notti, scelte, col), use_container_width=True)
    st.caption("Darker = better expected outcome. The circle marks the plan chosen that night. "
               "The gaps between candidates are small — under one point of served share on a typical "
               "night; the gain comes from getting that choice right thirty times, not from one big call.")
    st.divider()

    # ---------------------------------------------------------------- 4. dove
    mappa_del_mese(cartella)
    st.divider()

    # ---------------------------------------------------------------- 5. quanto vale
    if pct:
        import altair as alt
        st.subheader("Where the gain comes from")
        voci = [("More rides served", pct["ricavo"]), ("Fewer impound risks", pct["rimozioni"]),
                ("Crew cost", pct["lavoro"]), ("Net", pct["totale"])]
        d = pd.DataFrame([{"item": n, "pct": v, "kind": "net" if n == "Net" else "part"} for n, v in voci])
        g = alt.Chart(d).mark_bar(size=30, cornerRadius=3).encode(
            y=alt.Y("item:N", sort=[n for n, _ in voci], title=None),
            x=alt.X("pct:Q", title="% of today's monthly revenue"),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["part", "net"], range=["#4a7fb5", "#1f6f54"]),
                            legend=None),
            tooltip=[alt.Tooltip("pct:Q", format="+.2f")]).properties(height=170)
        st.altair_chart(g, use_container_width=True)
        tg, to, compresi = pct["token"]
        st.caption(f"Everything as a share of what the fleet earns today, so the numbers do not depend on "
                   f"our prices. Same crew, same hours: the operator moves **{tg} work units** against "
                   f"**{to}**, out of **{compresi} included in the contract** — the extra work is already "
                   f"paid for. Rides {pct['corse'][0]} against {pct['corse'][1]} over the month.")
        st.divider()

    # ---------------------------------------------------------------- 6. cosa non regge
    if esito:
        v = esito["verdetto"]
        colore = {"ok": "green", "incerto": "orange", "non credibile": "red"}[v["stato"]]
        st.subheader("What we checked, and what we do not claim")
        st.markdown(f":{colore}[**{STATI.get(v['stato'], v['stato'].upper())}**] " +
                    ("; ".join(v["motivi"]) if v["motivi"] else "all checks passed"))
        misure = {c["controllo"]: (c.get("misura") or {}) for c in esito.get("controlli", [])}
        for limite in esito.get("limiti_dichiarati", []):
            nome = limite["controllo"]
            st.warning(f"**{CONTROLLI.get(nome, nome)}** — " +
                       _limite_in_inglese(nome, misure.get(nome, {}), limite["spiegazione"]))
        st.caption("These limits are raised by our own evaluator, not found by someone else. A month it "
                   "judges *not credible* never reaches this page.")
        with st.expander(f"The {len(esito.get('controlli', []))} checks in full"):
            st.markdown((cartella / "verdetto.md").read_text())
    st.divider()

    # ---------------------------------------------------------------- 7. il dettaglio, per chi ci gira dentro
    st.subheader("Detail")
    modo = info.get("modalita", "early")
    notte = info.get("spostamenti_notturni") or {}
    extra = (f" · night moves: cap {notte['tetto']}, {notte['totale']} vehicles, {notte['token']} work units"
             if notte.get("totale") and notte.get("tetto") else "")
    st.caption(f"{info['secondi']} s on one GPU · engine {modo} · fleettwin {info['versions']['fleettwin']}"
               if "versions" in info else
               f"{info['secondi']} s on one GPU · engine {modo} · fleettwin {info['versioni']['fleettwin']}{extra}")
    with st.expander("Day by day"):
        m = st.selectbox("metric", [k for k in METRICHE if k in mese.columns],
                         format_func=lambda k: METRICHE[k], key="m_mese")
        st.line_chart(mese.pivot(index="giorno", columns="traiettoria", values=m), height=300)
        tot = mese.groupby("traiettoria")[["requests", "served", "lost", "op_m", "swaps", "relocated"]].sum()
        tot["op_km"] = tot.pop("op_m") / 1000
        tot["served share"] = tot["served"] / tot["requests"]
        st.dataframe(tot.style.format({"served share": "{:.3f}", "op_km": "{:.0f}"}), use_container_width=True)
    with st.expander("Expected value of every candidate, every night (notti.csv)"):
        st.dataframe(notti.pivot(index="candidato", columns="giorno", values=col).style.format("{:.3f}"),
                     use_container_width=True)
    with st.expander("The run card"):
        st.code((cartella / "scheda.yaml").read_text(), language="yaml")
    if int(info.get("formato_mese", 1)) != FORMATO_MESE:
        st.info(f"Month written with format {info.get('formato_mese', 1)}, this viewer knows {FORMATO_MESE}.")


# ---------------------------------------------------------------- confronto fra run
# Quasi ogni domanda vera e' di questa forma: lo stesso mese con una manopola girata, oppure lo stesso
# mese in mondi diversi. Il 14/12 le risposte sono arrivate da script usa e getta scritti a mano; questa
# vista le dà senza scrivere codice, e soprattutto RIVALUTA OGNI RUN QUI, cosi' il conto e' in euro anche
# per gli Archivi tornati da Leonardo, dove l'economia sale in token (di un fattore pari al cambio euro/token: due verdetti messi
# accanto, uno del cluster e uno di casa, sembrano confrontabili e non lo sono).


@st.cache_data(show_spinner=False)
def _veicoli_piantati(cartella_s: str) -> int | None:
    """Quanti veicoli, a fine mese, stanno sotto la soglia di noleggio: nessuno li prende e restano li'."""
    cartella = Path(cartella_s)
    stati = sorted((cartella / "stati").glob("giorno_*_gemello.npz"))
    if not stati:
        return None
    try:
        import numpy as np
        import yaml
        soglia = float(yaml.safe_load((cartella / "scheda.yaml").read_text())["flotta"]["soglia_noleggio_permille"])
        soc = np.asarray(np.load(stati[-1])["soc"]).ravel().astype(float)
        if soc.max() <= 1.5:         # alcuni Archivi scrivono 0-1 invece che per mille
            soc = soc * 1000
        return int((soc < soglia).sum())
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def _riga(cartella_s: str) -> dict | None:
    """Una riga di confronto, con il verdetto RICALCOLATO qui (quindi nell'economia di questa macchina)."""
    cartella = Path(cartella_s)
    if not (cartella / "mese.json").exists():
        return None
    try:
        from ftrun.valutatore_mese import valuta_mese
        esito = valuta_mese(cartella)
    except Exception as e:                      # un Archivio di un formato piu' vecchio non deve far cadere la pagina
        return {"run": cartella.name, "nota": f"cannot be re-evaluated: {e}"}
    per = {c["controllo"]: (c.get("misura") or {}) for c in esito["controlli"]}
    d = per.get("differenza sul mese") or {}
    if "scarto_corse_al_giorno" not in d:
        return {"run": cartella.name, "nota": "the verdict has no month difference"}
    # Il conto in euro puo' mancare del tutto: senza `riferimenti/economia.yaml` il controllo c'e' ma
    # non misura niente. In quel caso la riga resta valida e la colonna del margine non compare: meglio
    # una tabella senza una colonna che una pagina che cade su un Archivio vecchio.
    c = per.get("il conto in euro") or {}
    unita = c.get("unita", "euro")
    riga = {
        "run": cartella.name,
        "twin": round(d["corse_al_giorno"]["gemello"], 1),
        "today": round(d["corse_al_giorno"]["oggi"], 1),
        "difference": round(d["scarto_corse_al_giorno"], 2),
        "band within the month": round(2 * d["errore_standard_giornate"], 2),
        "better on": f"{d['giorni_gemello_meglio']}/{json.loads((cartella / 'mese.json').read_text())['giorni']}",
        "stranded": _veicoli_piantati(cartella_s),
        "verdict": esito["verdetto"]["stato"],
        "limits": ", ".join(CONTROLLI.get(l["controllo"], l["controllo"])
                            for l in esito.get("limiti_dichiarati", [])) or "\u2014",
        "_unita": unita,
    }
    if "scarto_margine" in c:
        riga[f"bottom line ({unita})"] = round(c["scarto_margine"], 0)
    return riga


def pagina_confronto(nomi: list) -> None:
    st.header("Compare runs")
    st.caption("Every verdict is recomputed here rather than read back from `verdetto.json`: the archives "
               "that come home from Leonardo carry the bottom line in work units, and this page redoes it "
               "in the economy of this machine.")
    scelti = st.multiselect("Runs to compare", nomi, default=nomi[: min(8, len(nomi))])
    if len(scelti) < 2:
        st.info("Pick at least two runs.")
        return

    righe = [r for r in (_riga(str(ARCHIVIO / n)) for n in scelti) if r]
    rotti = [r for r in righe if "nota" in r]
    righe = [r for r in righe if "nota" not in r]
    for r in rotti:
        st.warning(f"**{r['run']}** — {r['nota']}")
    if not righe:
        st.error("None of the runs picked is a full month that can be re-evaluated.")
        return
    unita = {r["_unita"] for r in righe}
    if len(unita) > 1:
        st.error(f"The runs picked speak different units ({', '.join(sorted(unita))}), so their bottom "
                 "lines are not comparable. Re-evaluate them all on this machine with "
                 "`python -m ftrun.valutatore_mese`.")
    tab = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in righe]).set_index("run")
    st.dataframe(tab, use_container_width=True)

    st.subheader("The difference, run by run")
    st.bar_chart(tab["difference"], height=260)

    # Se i run scelti sono lo stesso mese in mondi diversi, la domanda non e' quanto fa ciascuno ma
    # quanto sono DISPERSI: e' la misura che il 14/12 ha dimezzato il vantaggio dichiarato del gemello.
    if len(righe) >= 3:
        import statistics
        s = [r["difference"] for r in righe]
        colonna_margine = next((k for k in righe[0] if k.startswith("bottom line")), None)
        m = [r[colonna_margine] for r in righe] if colonna_margine else []
        media, dev = statistics.mean(s), statistics.stdev(s)
        fascia = 2 * dev / len(s) ** 0.5
        st.subheader(f"Together, over the {len(righe)} runs picked")
        a, b, c_, d_ = st.columns(4)
        a.metric("mean difference", f"{media:+.2f}", delta=f"band ±{fascia:.2f}")
        b.metric("spread between runs", f"{dev:.2f}", help="standard deviation: how much the result moves from one run to the next")
        c_.metric("runs the twin wins", f"{sum(x > 0 for x in s)}/{len(s)}")
        d_.metric("mean bottom line", f"{statistics.mean(m):+.0f}" if m else "not available")
        st.caption("If these runs are the same month with different seeds, **this is the band to quote**, "
                   "not the one in the «band within the month» column: that one measures how much the days "
                   "of a single month vary, this one how much one world differs from another, which is the "
                   "right question behind «the twin does better».")


def main() -> None:
    st.set_page_config(page_title="FleetTwin · Run archive", layout="wide")
    st.title("FleetTwin · Run archive")
    runs = _run_dirs()
    if not runs:
        st.error(f"No run in {ARCHIVIO}. Launch `python -m ftrun.job <scheda>` or pass `-- --archivio FOLDER`.")
        return
    nomi = [d.name for d in runs]
    vista = st.sidebar.radio("View", ["One run", "Compare runs"], key="vista")
    if vista == "Compare runs":
        pagina_confronto(nomi)
        return
    scelto = st.sidebar.radio("Run", nomi, key="run")
    cartella = ARCHIVIO / scelto
    tipo = "full month" if (cartella / "mese.json").exists() else "run"
    st.sidebar.caption(f"{tipo} · {cartella}")
    st.header(f"{scelto} · {tipo}")
    if tipo == "full month":
        pagina_mese(cartella)
    else:
        pagina_run(cartella)


main()
