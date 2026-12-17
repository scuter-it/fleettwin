"use strict";
// La pagina unica di FleetTwin. Parla solo con il server di questa macchina (ftrun.pagina).
// Non costruisce mai HTML da testo: ogni scritta entra con textContent, così una frase del modello
// o del verdetto non può diventare codice.

let stato = null, rapporto = null, bozza = null, ambito = 0, strato = "scarto";
let giroRapporto = 0, giroDomanda = 0, orologio = null;
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
const fmt = (x, cifre = 1) => x === null || x === undefined ? "—" : Number(x).toFixed(cifre);
const signed = (x, cifre = 1) => x === null || x === undefined ? "—" : `${x > 0 ? "+" : ""}${fmt(x, cifre)}`;
const ora = h => `${String(h).padStart(2, "0")}–${String(h + 1).padStart(2, "0")}`;
const SVG = "http://www.w3.org/2000/svg";
function svg(tag, attrs, text) { const n = document.createElementNS(SVG, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); if (text !== undefined) n.textContent = text; return n; }
function message(text, kind = "") { return el("p", `message ${kind}`, text); }

async function chiama(strada, corpo) {
  const opzioni = corpo === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json", "X-FleetTwin-Request": "pagina" }, body: JSON.stringify(corpo) };
  let risposta;
  try { risposta = await fetch(strada, opzioni); } catch (e) { throw Error("The page server does not answer. Is `python -m ftrun.pagina` still running?"); }
  let dati = null;
  try { dati = await risposta.json(); } catch (e) { /* una risposta senza JSON: vale l'errore sotto */ }
  if (!risposta.ok) throw Error((dati && dati.errore) || `Request failed (${risposta.status})`);
  return dati;
}

// ---------------------------------------------------------------- avvio: motore, Schede di base, esempi

async function avvia() {
  stato = await chiama("/api/stato");
  const m = stato.motore;
  $("engine-badge").textContent = m ? `● ${m.nome}` : "● no language engine";
  $("nim-status").textContent = m ? `Engine: ${m.nome}. ${m.remoto ? "Remote: euro amounts are never sent." : "On this machine."}` : "No engine configured: facts are chosen by fixed rules.";
  $("moves-count").textContent = `CATALOGUE · ${stato.mosse} MOVES`;
  const base = $("base"); base.replaceChildren();
  for (const b of stato.basi) { const o = el("option", "", `${b.nome}${b.valida ? "" : "  (not valid)"}`); o.value = b.nome; o.disabled = !b.valida; base.append(o); }
  const prima = stato.basi.find(b => b.valida); if (prima) base.value = prima.nome;
  descriviBase();
  $("examples").replaceChildren(...stato.esempi.map(e => { const b = el("button", "", e.caso); b.type = "button"; b.title = e.domanda; b.addEventListener("click", () => { $("draft-question").value = e.domanda; $("draft-question").focus(); }); return b; }));
  if (!m) { $("draft-submit").disabled = true; $("draft-result").replaceChildren(message(`${stato.senza_motore} Without an engine the question cannot be translated: you can still launch the base Scheda unchanged.`, "warn")); }
  $("reading-button").disabled = !m;
  $("ask-suggestions").replaceChildren(...[["Il verdetto è credibile? Perché?", "Why this verdict?"], ["Dove perde richieste il gemello?", "Where does it lose?"], ["Il gemello fa più corse del piano di oggi?", "More rides?"], ["Il risultato regge giorno per giorno?", "Does it hold day by day?"], ["Quali sono i limiti di questo risultato?", "What are the limits?"]]
    .map(([q, etichetta]) => { const b = el("button", "", etichetta); b.type = "button"; b.title = q; b.addEventListener("click", () => { $("ask-question").value = q; chiedi(); }); return b; }));
  if (stato.lancio) { mostraLancio(stato.lancio); if (stato.lancio.esito === "gira") segui(); }
  await caricaMesi();
}
function descriviBase() {
  const b = stato.basi.find(x => x.nome === $("base").value);
  $("base-note").textContent = !b ? "" : !b.valida ? `Not valid: ${b.nota}` : `${b.descrizione || "No description."}${b.mese ? ` · ${b.giorni} days · ${b.versioni} versions of tomorrow per night` : " · not a month: the page launches months only"}`;
}
$("base").addEventListener("change", descriviBase);

// ---------------------------------------------------------------- 01: dalla domanda alle mosse

async function traduci(domanda) {
  const esito = $("draft-result"); esito.replaceChildren(message(domanda ? "Asking the Orchestrator… a reasoning model can take a minute." : "Reading the base Scheda…"));
  $("draft-submit").disabled = true; $("draft-plain").disabled = true;
  try { bozza = await chiama("/api/bozza", { domanda, base: $("base").value }); mostraBozza(); }
  catch (e) { bozza = null; esito.replaceChildren(message(e.message, "bad")); mostraApprovazione(); }
  finally { $("draft-submit").disabled = !stato.motore; $("draft-plain").disabled = false; }
}
$("draft-form").addEventListener("submit", e => { e.preventDefault(); const d = $("draft-question").value.trim(); if (d) traduci(d); });
$("draft-plain").addEventListener("click", () => traduci(""));

function mostraBozza() {
  const esito = $("draft-result"); esito.replaceChildren();
  if (bozza.applicate.length) {
    const t = el("table", "moves"), testa = el("tr");
    for (const n of ["Move", "What it turns", "Before → after"]) testa.append(el("th", "", n));
    t.append(testa);
    for (const a of bozza.applicate) { const r = el("tr"), nome = el("td"); nome.append(el("code", "", a.mossa)); const cambio = el("td", "arrow", `${a.prima === null ? "—" : a.prima} → ${a.valore}`); r.append(nome, el("td", "", a.cosa), cambio); t.append(r); }
    esito.append(t);
  } else esito.append(message(bozza.domanda ? "No move: the Orchestrator says this question cannot be turned into moves of the catalogue. The draft equals the base Scheda." : "No question, no move: the draft is the base Scheda unchanged."));
  if (bozza.scartate.length) esito.append(message("Discarded by the catalogue check: " + bozza.scartate.map(s => `${s.mossa} = ${s.valore} (${s.motivo})`).join("; "), "warn"));
  if (bozza.perche) esito.append(el("p", "sub", `Why, in the model's words: ${bozza.perche}`));
  const d = el("details", "yaml"); d.append(el("summary", "", `Read the draft Scheda · ${bozza.nome}`), el("pre", "", bozza.yaml)); esito.append(d);
  mostraApprovazione();
}

// ---------------------------------------------------------------- 02: approva e lancia

function mostraApprovazione() {
  const radice = $("launch-draft"); radice.replaceChildren();
  if (!bozza) { radice.append(el("p", "draft-empty", "No draft yet. Write a question, or use the base Scheda unchanged.")); return; }
  const scatola = el("div", "draft-box"), dl = el("dl");
  scatola.append(el("strong", "", bozza.nome));
  for (const [k, v] of [["Started from", bozza.base], ["Moves applied", bozza.applicate.length ? bozza.applicate.map(a => `${a.mossa} = ${a.valore}`).join(", ") : "none"], ["Length", bozza.mese ? `${bozza.giorni} days, ${bozza.versioni} versions of tomorrow per night` : "not a month"]]) dl.append(el("dt", "", k), el("dd", "", v));
  scatola.append(dl); radice.append(scatola);
  if (bozza.in_archivio) {
    radice.append(message(bozza.ha_verdetto ? "A run with this name is already in the Archive: nothing is overwritten. Open its verdict below." : "A run with this name is already in the Archive, without a verdict yet. Nothing is overwritten.", "warn"));
    if (bozza.ha_verdetto) { const b = el("button", "explain-button", "Open its verdict"); b.type = "button"; b.addEventListener("click", () => apriRun(bozza.nome)); radice.append(b); }
    return;
  }
  if (!bozza.mese) { radice.append(message("This Scheda is not a month: the page launches months only.", "warn")); return; }
  const riga = el("label", "approve"), spunta = el("input"); spunta.type = "checkbox"; spunta.id = "approve-check";
  riga.append(spunta, el("span", "", "I have read the draft Scheda and I approve it. Launch the month on this machine, then the evaluator."));
  const vai = el("button", "explain-button", "Approve and launch"); vai.type = "button"; vai.disabled = true;
  spunta.addEventListener("change", () => { vai.disabled = !spunta.checked; });
  vai.addEventListener("click", async () => {
    vai.disabled = true;
    try { mostraLancio(await chiama("/api/lancia", { id: bozza.id, approvata: spunta.checked })); radice.replaceChildren(scatola); segui(); }
    catch (e) { $("launch-status").replaceChildren(message(e.message, "bad")); vai.disabled = !spunta.checked; }
  });
  radice.append(riga, vai);
}

function mostraLancio(l) {
  const radice = $("launch-status"); radice.replaceChildren();
  const passi = el("div", "steps"), fallito = l.esito === "fallito", finito = l.esito === "finito";
  const durata = `${Math.floor(l.secondi / 60)} min ${String(l.secondi % 60).padStart(2, "0")} s`;
  l.passi.forEach((nome, i) => {
    const qui = l.passi.indexOf(l.passo), fatto = finito || i < qui, adesso = !finito && i === qui;
    const riga = el("div", `step ${fatto ? "done" : adesso ? (fallito ? "bad" : "now") : ""}`);
    const titolo = nome === "simulazione" ? `The month · ${l.giorni_fatti} of ${l.giorni} days` : "The evaluator";
    riga.append(el("span", "dot", fatto ? "✓" : adesso && fallito ? "!" : String(i + 1)), el("span", "", titolo), el("small", "", adesso && !fallito ? "running" : fatto ? "done" : adesso ? "failed" : "waiting"));
    if (nome === "simulazione") { const p = el("div", "progress"), dentro = el("div"); dentro.style.width = `${100 * l.giorni_fatti / Math.max(1, l.giorni)}%`; p.append(dentro); riga.append(p); }
    passi.append(riga);
  });
  radice.append(el("p", "sub", `Run ${l.run} · ${durata}`), passi);
  if (fallito) { radice.append(message("The run stopped. Last lines of its log:", "bad"), el("pre", "", l.errore)); }
  if (finito) { const b = el("button", "explain-button", "Open the verdict"); b.type = "button"; b.addEventListener("click", () => apriRun(l.run)); radice.append(message("Done: month and verdict are in the Archive.", "good"), b); }
}
function segui() {
  clearInterval(orologio);
  orologio = setInterval(async () => {
    try {
      const { lancio } = await chiama("/api/lancio"); if (!lancio) return clearInterval(orologio);
      mostraLancio(lancio);
      if (lancio.esito !== "gira") { clearInterval(orologio); if (lancio.esito === "finito") apriRun(lancio.run); }
    } catch (e) { clearInterval(orologio); $("launch-status").append(message(e.message, "bad")); }
  }, 3000);
}

// ---------------------------------------------------------------- 03: l'Archivio e il verdetto

async function caricaMesi(scelto) {
  const mesi = await chiama("/api/mesi"), run = $("run"), prima = scelto || run.value;
  run.replaceChildren();
  if (!mesi.length) { const o = el("option", "", "The Archive has no month yet"); o.value = ""; run.append(o); $("content").hidden = true; $("run-description").textContent = "Launch a month above: its verdict appears here."; return; }
  for (const m of mesi) { const o = el("option", "", `${m.run} · ${m.verdetto || "no verdict yet"}`); o.value = m.run; run.append(o); }
  run.value = mesi.some(m => m.run === prima) ? prima : (mesi.find(m => m.verdetto) || mesi[0]).run;
  await caricaRapporto();
}
async function apriRun(nome) { await caricaMesi(nome); $("verdict").scrollIntoView(); }
$("run").addEventListener("change", caricaRapporto);
$("reload-runs").addEventListener("click", () => caricaMesi());

async function caricaRapporto() {
  const giro = ++giroRapporto, nome = $("run").value;
  if (!nome) return;
  $("content").setAttribute("aria-busy", "true");
  try { const r = await chiama(`/api/rapporto/${encodeURIComponent(nome)}`); if (giro !== giroRapporto) return; disegna(r); }
  catch (e) { if (giro !== giroRapporto) return; rapporto = null; $("content").hidden = true; $("error").hidden = false; $("error").textContent = e.message; $("run-description").textContent = ""; }
}

function metric(label, value, note, cls = "") { const card = el("article", "metric"); card.append(el("label", "", label), el("strong", cls, value), el("p", "", note)); return card; }
const TONO = { "ok": "", "incerto": "fail", "non credibile": "bad", "sfavorevole": "bad" };
const SEGNO = { "ok": ["", "✓"], "attenzione": ["warn", "!"], "fallito": ["bad", "✕"], "non verificabile": ["none", "?"] };

function disegna(r) {
  rapporto = r; ambito = 0; ++giroDomanda;
  $("content").hidden = false; $("error").hidden = true; $("content").setAttribute("aria-busy", "false");
  $("ask-result").replaceChildren(); $("reading-result").replaceChildren();
  const k = r.contesto, c = r.corse, dp = r.dove_perde;
  $("run-description").textContent = k.descrizione || "";
  $("fleet-context").textContent = `${k.veicoli} VEHICLES · SHIFTS ${JSON.stringify(k.turni)} · SAME RESOURCES FOR BOTH`;
  $("sample-context").textContent = `${k.giorni} DAYS FROM ${k.prima_data || "—"} · ${k.candidati} CANDIDATE PLANS · ${k.versioni_di_domani} VERSIONS OF TOMORROW`;
  $("code-context").textContent = `CODE ${Object.entries(k.codice || {}).map(([a, b]) => `${a} ${b}`).join(" · ") || "—"}`;
  const totale = dp.disponibile ? dp.ambiti[0].totale : null;
  $("metrics").replaceChildren(
    metric("Extra rides per day · twin minus today's plan", signed(c.scarto, 2), c.percento === null ? "Simulated rides" : `${signed(c.percento, 1)}% · simulated rides, not bookings`, c.scarto > 0 ? "positive" : ""),
    metric("Verdict of the evaluator", r.verdetto.stato, "Fixed code. No model can change it.", TONO[r.verdetto.stato] ? "warning" : ""),
    metric("Days the twin does better · same · worse", `${c.giorni_meglio} · ${c.giorni_pari} · ${c.giorni_peggio}`, `Out of ${r.giorni.length} days of the month`),
    metric("Requests left without a vehicle / day", totale ? fmt(totale.gemello, 1) : "—", totale ? `Today's plan ${fmt(totale.oggi, 1)} · difference ${signed(totale.scarto, 2)}` : "Not available for this run", totale && totale.scarto > 0 ? "warning" : ""));

  const st = el("div", `status ${TONO[r.verdetto.stato] ?? "fail"}`); st.append(el("strong", "", `Verdict: ${r.verdetto.stato}`), el("span", "", "RULES ONLY")); $("disposition").replaceChildren(st);
  $("reasons").replaceChildren(...r.verdetto.motivi.map(m => el("li", "", m)));
  $("checks").replaceChildren(...r.controlli.map(x => { const [cls, segno] = SEGNO[x.esito] || ["none", "?"], det = el("details", `check ${cls}`), sum = el("summary"); sum.append(el("span", "mark", segno), el("b", "", x.controllo), el("span", "", x.esito + (x.riservato ? " · stays on this machine" : ""))); det.append(sum, el("p", "", x.spiegazione || "")); return det; }));
  $("limits").replaceChildren(...[...r.limiti_dichiarati.map(l => `${l.controllo}: ${l.spiegazione}`), ...r.limiti_della_tappa].map(t => el("li", "", t)));

  const chart = $("ride-chart"); chart.replaceChildren(); const max = Math.max(c.gemello, c.oggi, 1);
  for (const [chi, nome, cls] of [["oggi", "Today's plan", "baseline"], ["gemello", "Twin", "candidate"]]) { const row = el("div", "bar-row"), track = el("div", "bar-track"), fill = el("div", `bar-fill ${cls}`); fill.style.width = `${c[chi] / max * 100}%`; track.append(fill); row.append(el("span", "", `${nome} · rides/day`), track, el("strong", "", fmt(c[chi], 2))); chart.append(row); }
  disegnaGiorni(r.giorni);
  const voci = r.indici.voci.filter(v => v.gemello !== null && v.gemello !== undefined);
  const tab = el("table", "evidence-table"), testa = el("tr"); for (const n of ["Index", "Twin", "Today's plan", "Difference"]) { const th = el("th", "", n); th.scope = "col"; testa.append(th); } tab.append(testa);
  for (const v of voci) { const tr = el("tr"); tr.append(el("td", "", `${v.indice} (${v.unita || "—"})${v.riservato ? " · stays on this machine" : ""}`), el("td", "", fmt(v.gemello, v.cifre ?? 2)), el("td", "", fmt(v.oggi, v.cifre ?? 2)), el("td", "", signed(v.scarto, v.cifre ?? 2))); tab.append(tr); }
  $("indices").replaceChildren(voci.length ? tab : el("p", "sub", "No index available for this run."));
  disegnaDove();
  $("raw").textContent = JSON.stringify(r, null, 1); $("run-id").textContent = `RUN ${r.run} · ${r.impronta}`;
}

function disegnaGiorni(giorni) {
  const radice = $("day-chart"); radice.replaceChildren();
  const buoni = giorni.filter(g => g.scarto !== null); if (!buoni.length) { radice.append(el("p", "sub", "Day-by-day comparison not available.")); return; }
  const xs = buoni.map(g => g.scarto), alto = Math.max(1, ...xs.map(Math.abs)), L = 520, H = 120, passo = (L - 40) / buoni.length, zero = H / 2;
  const titolo = el("div", "seed-label"); titolo.append(el("span", "", "Rides of the twin minus today's plan, day by day"), el("strong", "", `${signed(Math.min(...xs), 0)} to ${signed(Math.max(...xs), 0)}`)); radice.append(titolo);
  const s = svg("svg", { viewBox: `0 0 ${L} ${H + 16}`, role: "img", "aria-label": `Daily difference in rides over ${buoni.length} days, from ${Math.min(...xs)} to ${Math.max(...xs)}` });
  s.append(svg("line", { x1: 30, y1: zero, x2: L - 10, y2: zero, stroke: "#9baea3", "stroke-dasharray": "3 3" }), svg("text", { x: 4, y: zero + 3, "font-size": 9, fill: "#687b77" }, "0"));
  buoni.forEach((g, i) => { const h = Math.abs(g.scarto) / alto * (zero - 8), b = svg("rect", { x: 32 + i * passo, y: g.scarto >= 0 ? zero - h : zero, width: Math.max(2, passo - 3), height: Math.max(1, h), rx: 1.5, fill: g.scarto > 0 ? "#e96a23" : g.scarto < 0 ? "#5a8098" : "#b6c1b5" }); b.append(svg("title", {}, `Day ${g.giorno}${g.data ? " · " + g.data : ""}: twin ${fmt(g.gemello, 0)}, today's plan ${fmt(g.oggi, 0)} (${signed(g.scarto, 0)}) · plan chosen: ${g.piano_scelto || "—"}`)); s.append(b); });
  s.append(svg("text", { x: 32, y: H + 12, "font-size": 9, fill: "#687b77" }, "day 1"), svg("text", { x: L - 10, y: H + 12, "font-size": 9, fill: "#687b77", "text-anchor": "end" }, `day ${buoni.length}`));
  radice.append(s);
}

// ---------------------------------------------------------------- 04: dove perde

function colore(t, divergente) {
  const mescola = (a, b, q) => `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * q)).join(",")})`;
  if (!divergente) return mescola([238, 245, 231], [24, 102, 78], t);
  return t >= 0 ? mescola([243, 245, 242], [194, 70, 26], t) : mescola([243, 245, 242], [47, 127, 134], -t);
}
function tabella(titolo, righe, etichetta) {
  const sez = el("section"); sez.append(el("h3", "", titolo));
  if (!righe.length) { sez.append(el("p", "sub", "None: in these days the twin loses no more than today's plan here.")); return sez; }
  const t = el("table", "evidence-table"), testa = el("tr"); for (const n of ["", "Twin", "Today's plan", "Extra lost"]) { const th = el("th", "", n); th.scope = "col"; testa.append(th); } t.append(testa);
  for (const r of righe) { const tr = el("tr"); tr.append(el("td", "", etichetta(r)), el("td", "", fmt(r.gemello, 2)), el("td", "", fmt(r.oggi, 2)), el("td", r.scarto > 0 ? "extra-lost" : "", signed(r.scarto, 2))); t.append(tr); }
  sez.append(t); return sez;
}
function disegnaDove() {
  const radice = $("where-body"), dp = rapporto.dove_perde, scelta = $("scope-toggle");
  radice.replaceChildren(); scelta.replaceChildren();
  for (const s of ["scarto", "gemello", "oggi"]) $("map-" + s).setAttribute("aria-pressed", String(s === strato));
  if (!dp.disponibile) { radice.append(message(`Not available for this run: ${dp.nota || "the month was run before this section existed."} Run the month again to have it.`, "warn")); return; }
  dp.ambiti.forEach((a, i) => { const b = el("button", "", i === 0 ? `Whole month · ${a.quanti_giorni} days` : `Days the twin makes fewer rides · ${a.quanti_giorni}`); b.type = "button"; b.setAttribute("aria-pressed", String(i === ambito)); b.addEventListener("click", () => { ambito = i; disegnaDove(); }); scelta.append(b); });
  const a = dp.ambiti[ambito], diverge = strato === "scarto";
  const griglia = el("div", "where-grid"), sinistra = el("div"), destra = el("div", "where-tables");
  // la mappa: un esagono per sigla, alla posizione che il rapporto dà (senza coordinate vere)
  const valori = Object.fromEntries(a.per_esagono.map(r => [r.sigla, r[strato]]));
  const tetto = Math.max(1e-9, ...a.per_esagono.map(r => diverge ? Math.abs(r.scarto) : Math.max(r.gemello, r.oggi)));
  // passo e inclinazione della griglia si ricavano dai vicini: gli esagoni veri non sono dritti
  const punti = rapporto.mappa, vicini = [];
  for (let i = 0; i < Math.min(punti.length, 80); i++) { let meglio = null; for (let j = 0; j < punti.length; j++) if (i !== j) { const d = Math.hypot(punti[i].x - punti[j].x, punti[i].y - punti[j].y); if (!meglio || d < meglio.d) meglio = { d, ang: Math.atan2(punti[j].y - punti[i].y, punti[j].x - punti[i].x) }; } if (meglio) vicini.push(meglio); }
  vicini.sort((a, b) => a.d - b.d);
  const mediano = vicini.length ? vicini[Math.floor(vicini.length / 2)] : { d: 6, ang: 0 }, giro = mediano.ang + Math.PI / 6;
  const raggio = mediano.d / Math.sqrt(3) * 0.97, ys = punti.map(p => p.y), su = Math.min(...ys) - 3, giu = Math.max(...ys) + 3;
  const lettura = el("p", "map-readout", "Hover a hexagon to read it; click it to ask about it."), mappa = el("div"); mappa.id = "map";
  const s = svg("svg", { viewBox: `0 ${su} 100 ${giu - su}`, role: "img", "aria-label": `Lost requests per hexagon, ${a.ambito}` });
  const righe = Object.fromEntries(a.per_esagono.map(r => [r.sigla, r])), evidenza = new Set(a.esagoni_peggiori.slice(0, 5).map(r => r.sigla));
  for (const p of punti) {
    const v = valori[p.sigla] ?? 0, t = diverge ? Math.max(-1, Math.min(1, v / tetto)) : Math.min(1, v / tetto);
    const poly = svg("polygon", { points: Array.from({ length: 6 }, (_, i) => { const ang = giro + i * Math.PI / 3; return `${(p.x + raggio * Math.cos(ang)).toFixed(2)},${(p.y + raggio * Math.sin(ang)).toFixed(2)}`; }).join(" "), fill: colore(t, diverge), stroke: evidenza.has(p.sigla) ? "#172f3e" : "#ffffff", "stroke-width": evidenza.has(p.sigla) ? 0.45 : 0.15 });
    const r = righe[p.sigla], testo = `${p.sigla}: twin ${fmt(r.gemello, 2)}, today's plan ${fmt(r.oggi, 2)}, difference ${signed(r.scarto, 2)} lost requests/day`;
    poly.append(svg("title", {}, testo));
    poly.addEventListener("mouseenter", () => { lettura.textContent = testo; });
    poly.addEventListener("click", () => { $("ask-question").value = `Cosa succede in ${p.sigla}?`; $("ask-evidence").scrollIntoView(); chiedi(); });
    s.append(poly);
  }
  mappa.append(s);
  const scala = el("div", `map-scale ${diverge ? "diverging" : ""}`); scala.append(el("span", "", diverge ? "Twin loses fewer" : "Fewer lost requests"), el("div"), el("span", "", diverge ? "Twin loses more" : "More"));
  sinistra.append(mappa, lettura, scala, el("p", "footnote", `${a.ambito} · ${dp.unita}. The five hexagons with a dark edge are where the twin loses most compared with today's plan. Positions are drawn to scale but carry no street or coordinate.`));
  // le ore: barre dello scarto, ora per ora
  const ore = el("div", "hours"), L = 480, H = 110, zero = H / 2, altoOre = Math.max(1e-9, ...a.per_ora.map(r => Math.abs(r.scarto))), so = svg("svg", { viewBox: `0 0 ${L} ${H + 14}`, role: "img", "aria-label": "Extra lost requests of the twin by hour of the day" });
  so.append(svg("line", { x1: 0, y1: zero, x2: L, y2: zero, stroke: "#9baea3", "stroke-dasharray": "3 3" }));
  a.per_ora.forEach(r => { const h = Math.abs(r.scarto) / altoOre * (zero - 6), b = svg("rect", { x: r.ora * 20 + 2, y: r.scarto >= 0 ? zero - h : zero, width: 16, height: Math.max(0.8, h), rx: 1.5, fill: r.scarto > 0 ? "#c2461a" : r.scarto < 0 ? "#2f7f86" : "#b6c1b5" }); b.append(svg("title", {}, `${ora(r.ora)}: twin ${fmt(r.gemello, 2)}, today's plan ${fmt(r.oggi, 2)} (${signed(r.scarto, 2)})`)); so.append(b); if (r.ora % 3 === 0) so.append(svg("text", { x: r.ora * 20 + 10, y: H + 11, "font-size": 9, fill: "#687b77", "text-anchor": "middle" }, String(r.ora).padStart(2, "0"))); });
  ore.append(el("h3", "", "By hour of the day · twin minus today's plan"), so, el("p", "footnote", "Above the line the twin loses more requests than today's plan in that hour; below, fewer."));
  destra.append(ore, tabella("Hexagons where the twin loses most", a.esagoni_peggiori, r => r.sigla), tabella("Hours where the twin loses most", a.ore_peggiori, r => ora(r.ora)), tabella("Hexagon and hour together", a.esagono_ora_peggiori, r => `${r.sigla} · ${ora(r.ora)}`));
  griglia.append(sinistra, destra);
  const note = el("div", "abstention"); note.append(el("strong", "", "What this section does not say"), el("span", "", dp.note.join(" ")));
  if (!dp.quadra_con_mese_csv) radice.append(message("Warning: the totals of this section do not match the month's own table. Do not rely on it.", "bad"));
  radice.append(griglia, note);
}
for (const s of ["scarto", "gemello", "oggi"]) $("map-" + s).addEventListener("click", () => { strato = s; if (rapporto) disegnaDove(); });

// ---------------------------------------------------------------- 05: le domande sul risultato

async function chiedi() {
  if (!rapporto) return;
  const domanda = $("ask-question").value.trim(), radice = $("ask-result"), giro = ++giroDomanda; if (!domanda) return;
  radice.replaceChildren(message(stato.motore ? "Building the fact catalogue and asking the model to choose…" : "Choosing facts by fixed rules…")); $("ask-submit").disabled = true;
  try {
    const a = await chiama("/api/chiedi", { run: rapporto.run, impronta: rapporto.impronta, domanda }); if (giro !== giroDomanda) return;
    radice.replaceChildren(el("p", "answer-head", `${a.fonte === "modello" ? `Facts chosen by ${a.motore}` : "Facts chosen by fixed rules"} · verdict «${a.verdetto}» · report ${a.impronta}`));
    if (a.messaggio) radice.append(message(a.messaggio, a.stato === "risposta" ? "" : "warn"));
    for (const f of a.fatti) { const voce = el("div", "ask-fact"); voce.append(el("span", "", f.testo)); if (f.fonti.length) { const d = el("details", "source-details"); d.append(el("summary", "", `Where this comes from (${f.fonti.length})`), el("pre", "", f.fonti.join("\n"))); voce.append(d); } radice.append(voce); }
    const confini = el("ul", "ask-boundaries"); for (const c of a.confini) confini.append(el("li", "", c)); radice.append(confini);
  } catch (e) { if (giro === giroDomanda) radice.replaceChildren(message(e.message, "bad")); }
  finally { $("ask-submit").disabled = false; }
}
$("ask-form").addEventListener("submit", e => { e.preventDefault(); chiedi(); });

$("reading-button").addEventListener("click", async () => {
  if (!rapporto) return; const radice = $("reading-result"), bottone = $("reading-button");
  radice.replaceChildren(message("Asking the Orchestrator… a reasoning model can take a minute.")); bottone.disabled = true;
  try {
    const l = await chiama("/api/lettura", { run: rapporto.run, impronta: rapporto.impronta }); radice.replaceChildren();
    const riga = el("p", "ask-message"); riga.append(el("span", `pill ${l.risposta === "risponde" ? "yes" : l.risposta === "non risponde" ? "no" : ""}`, l.risposta.toUpperCase()), el("span", "", l.domanda ? `to the question: «${l.domanda}»` : "this run has no starting question (Scheda written by hand)")); radice.append(riga);
    if (l.proposte.length) { const t = el("table", "moves"), testa = el("tr"); for (const n of ["Proposed move", "What it turns", "Now → proposed"]) testa.append(el("th", "", n)); t.append(testa); for (const p of l.proposte) { const tr = el("tr"), nome = el("td"); nome.append(el("code", "", p.mossa)); tr.append(nome, el("td", "", p.cosa), el("td", "arrow", `${p.prima === null ? "—" : p.prima} → ${p.valore}`)); t.append(tr); } radice.append(t); }
    else radice.append(el("p", "sub", "No move proposed inside the catalogue."));
    if (l.scartate.length) radice.append(message("Discarded by the catalogue check: " + l.scartate.map(s => `${s.mossa} = ${s.valore} (${s.motivo})`).join("; "), "warn"));
    if (l.perche) radice.append(el("p", "sub", `Why, in the model's words: ${l.perche}`));
    radice.append(el("p", "footnote", `Judgement by ${l.motore}. A proposal is not a run: to try it, write it as a question at the top and approve the draft.`));
  } catch (e) { radice.replaceChildren(message(e.message, "bad")); }
  finally { bottone.disabled = !stato.motore; }
});

$("download").addEventListener("click", () => { if (!rapporto) return; const url = URL.createObjectURL(new Blob([JSON.stringify(rapporto, null, 1)], { type: "application/json" })), a = el("a"); a.href = url; a.download = `fleettwin-rapporto-${rapporto.run}.json`; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); });

avvia().catch(e => { $("error").hidden = false; $("error").textContent = e.message; });
