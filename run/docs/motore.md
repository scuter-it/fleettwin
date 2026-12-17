# Il motore linguistico: quale modello, e come si accende

`ftrun` non ha un modello scritto dentro, di proposito: `ftrun/linguaggio.py` parla con qualunque
servizio compatibile con l'API OpenAI, e quale sia lo dicono tre variabili d'ambiente. Questa
pagina dice **quale abbiamo usato noi**, perché senza quel dato i numeri dell'esame non sono
ripetibili: 0,944 non vuol dire niente se non si sa contro che cosa è stato misurato.

## Quello che usiamo

```bash
export FTRUN_LLM_URL=https://integrate.api.nvidia.com/v1
export FTRUN_LLM_MODELLO=nvidia/nemotron-3.5-lightning-30b-a3b
export FTRUN_LLM_CHIAVE_FILE=~/.chiave_nvidia      # la chiave sta fuori dal repository
export FTRUN_LLM_GETTONI=8000                      # serve: vedi sotto
export FTRUN_LLM_SECONDI=300                       # serve: vedi sotto
```

C'è `motore.esempio.sh` alla radice con queste righe: `source motore.esempio.sh`.

La chiave si prende dal proprio account su build.nvidia.com (pagina di un modello, «Get API Key»),
comincia per `nvapi-` e **non entra nel repository**: sta in un file fuori, letto da
`FTRUN_LLM_CHIAVE_FILE`. L'accesso gratuito è dichiarato per prova e valutazione.

## Perché quel modello, e non uno più grande

Misurato il 16/12/2026 sulla partizione di treno dell'esame, 9 casi:

| Modello | Punteggio | Esatti |
|---|---|---|
| chi tira a caso (il pavimento) | 0,062 | — |
| `nemotron-3.5-lightning-30b-a3b` | **0,944** | 8 su 9 |
| `nemotron-3.5-super-vl-120b-a12b` | **0,944** | 8 su 9 |
| `nemotron-3-ultra-550b-a55b` | non misurabile | il servizio risponde 503 |

Due modelli che differiscono di quattro volte in dimensione danno lo stesso punteggio e **sbagliano
lo stesso caso nello stesso modo**. Quindi la taglia non è la leva, e si tiene il piccolo: più
veloce, e abbastanza leggero da poter girare un giorno su una macchina nostra — che è anche il modo
più semplice di chiudere il discorso riservatezza, perché da un modello in casa non esce niente.

## Le due impostazioni che non sono un dettaglio

Il modello che usiamo **ragiona ad alta voce**: prima di rispondere scrive il suo ragionamento, e
quel ragionamento consuma gettoni e tempo.

- `FTRUN_LLM_GETTONI=8000` — con il tetto di casa (2000) si ferma a metà ragionamento e la risposta
  non arriva mai. L'errore lo dice: «si è fermato per lunghezza».
- `FTRUN_LLM_SECONDI=300` — con i 90 di casa il tempo scade. Succedeva davvero: tre giri di esame
  persi prima che il tempo scaduto diventasse un errore nostro invece di un errore che porta giù
  tutta la serie.

Un modello che risponde e basta non ha bisogno di nessuna delle due.

## Chi traduce e chi riflette possono essere due

In `ftrun/evoluzione.py` i mestieri sono due. **Tradurre** la domanda in mosse lo fa il modello che
stiamo misurando, e dev'essere quello che poi gira davvero. **Riflettere** — leggere com'è andata e
riscrivere le istruzioni — è il lavoro difficile, e conviene darlo al più bravo che si ha: costa
poco, una chiamata ogni minibatch e non una per caso.

```bash
python -m ftrun.evoluzione --budget 150 \
    --modello-riflessione nvidia/nemotron-3.5-super-vl-120b-a12b
```

Senza quell'opzione riflette lo stesso modello che traduce: funziona, ma è come farsi correggere il
compito da chi l'ha scritto.

## Un modello in casa

`localhost` e `127.0.0.1` non sono considerati remoti, e con un motore in casa cadono i limiti su
quello che può uscire (`ftrun/orchestratore.py`, la guardia). Basta puntare l'indirizzo a un
`vllm` o a un `llama.cpp` che espone l'API compatibile:

```bash
export FTRUN_LLM_URL=http://localhost:8000/v1
export FTRUN_LLM_MODELLO=<quello che il server ha caricato>
```

La chiave non serve. Il resto del progetto non cambia di una riga.
