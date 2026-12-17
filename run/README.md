# FleetTwin run: from a manager's question to a verdict

`ftrun` is the loop built around the FleetTwin simulator. A fleet manager asks a question in plain
words; an LLM (the Orchestrator) translates it into changes to a run card (the *Scheda*); a person
approves the card; the simulator plays a whole month, night after night, choosing every night among
several "versions of tomorrow"; the Evaluator (*Valutatore*) checks the month against five tests and
writes a verdict; a local page shows the verdict, where the twin loses requests, and answers
questions about the result using only facts computed by code.

The code and the docs in `docs/` are written in Italian. This folder holds **code and invented
examples only**: no real fleet figures, no contract values, no real map cells.

    question -> Orchestrator (LLM) -> Scheda -> a person approves -> ftrun.mese (GPU)
             -> Archive -> ftrun.valutatore_mese -> verdict -> the page

## What you bring

Everything that describes *your* fleet stays outside the repository, in a data folder of your own
(here `~/FleetTwin_dati`):

| What | How you get it |
|---|---|
| A City Model (`.npz`, schema 3 or 4) | build it with the `scm` package of this repository, see [docs/citymapper](../docs/citymapper/README.md) |
| References (`milano.yaml`, `economia.yaml`, `zone.csv`, `rimozioni_per_esagono.csv`) | copy `riferimenti/segnaposto/` and replace the placeholder values with yours: same keys |
| Your Schede | start from `esempi/scheda_mese_prova.yaml` and write your fleet size, consumption, shifts and rules |

`FTRUN_RIFERIMENTI` says where your `milano.yaml` is (the other reference files and the `layout/`
folder sit next to it). `FTRUN_MODELLO_BASE` says where the City Model folder is, whatever path the
Scheda names. Without your references the code still runs on the placeholders in
`riferimenti/segnaposto/`: the verdicts then mean nothing, and that is their purpose.

## Install

From the root of the repository, Python 3.11 or later and a PyTorch build for your GPU:

    pip install -e '.[citymapper]'
    pip install pyyaml pandas pytest

## Try it

    cd run
    export FTRUN_RIFERIMENTI=riferimenti/segnaposto/milano.yaml    # or your own file
    export FTRUN_MODELLO_BASE=~/FleetTwin_dati/modello-citta        # your City Model folder
    python -m pytest -q                                             # no private data needed

    # one month, then its verdict
    python -m ftrun.mese esempi/scheda_mese_prova.yaml --archivio ~/FleetTwin_dati/archivio
    python -m ftrun.valutatore_mese ~/FleetTwin_dati/archivio/mese_prova

    # the single page: ask, approve, launch, read the verdict
    python -m ftrun.pagina --archivio ~/FleetTwin_dati/archivio      # http://127.0.0.1:8765

The page works without a language model (rules choose the facts). To let a model draft the Scheda
and choose the facts, set the engine as in `motore.esempio.sh`: any OpenAI-compatible endpoint, the
key in a file outside the repository. See [docs/pagina.md](docs/pagina.md) and
[docs/motore.md](docs/motore.md).

## The same month in many worlds

One month is one draw. To tell a real advantage from luck, play the same Scheda with different
seeds and judge them together:

    python -m ftrun.varianti esempi/scheda_mese_demo.yaml --quanti 20 --uscita ~/FleetTwin_dati/schede-semi
    for s in ~/FleetTwin_dati/schede-semi/*.yaml; do
        python -m ftrun.mese "$s" --archivio ~/FleetTwin_dati/archivio-semi
    done
    for m in ~/FleetTwin_dati/archivio-semi/*/; do python -m ftrun.valutatore_mese "$m"; done
    python -m ftrun.valutatore_semi ~/FleetTwin_dati/archivio-semi/*/

The months are independent: on a cluster, give each one its own job (or several per GPU). Only this
part needs a GPU; the page, the Orchestrator and the Evaluator run on a laptop.

A Scheda can also compare starting layouts (`candidati.layout`, as in `esempi/scheda_demo_finale.yaml`).
Build yours from the first state of a month already played:

    python -m ftrun.layout --stato ~/FleetTwin_dati/archivio/mese_prova/stati/giorno_00_inizio.npz \
        --modello ~/FleetTwin_dati/modello-citta/days/anno_base.npz --uscita <your references>/layout

## Where things are

| Path | What |
|---|---|
| `ftrun/scheda.py`, [docs/formati/C-scheda.md](docs/formati/C-scheda.md) | the Scheda: every key, checked before a run |
| `ftrun/mese.py` | the month, decided night by night |
| `ftrun/valutatore_mese.py`, `ftrun/valutatore_semi.py` | the verdict on one month and on many seeds |
| `ftrun/dove_perde.py` | lost requests per map cell and hour: shown, never weighed in the verdict |
| `ftrun/orchestratore.py`, [docs/orchestratore.md](docs/orchestratore.md) | the LLM that drafts the Scheda and reads the verdict |
| `ftrun/evoluzione.py`, `ftrun/esame.py`, [docs/evoluzione.md](docs/evoluzione.md) | the prompt evolved with GEPA and its exam (`esempi/domande/`) |
| `ftrun/pagina/`, [docs/pagina.md](docs/pagina.md) | the single local page |
| `ftrun/rapporto.py`, `ftrun/fatti.py` | Archive to page, and the code-written facts the model may choose from |
| [docs/formati/D-archivio.md](docs/formati/D-archivio.md) | what a run leaves on disk |
| `riferimenti/segnaposto/` | placeholder references: the keys are real, the values are not |

The page's look and the idea of code-written facts chosen by a model come from the review demo
prepared by the project's NVIDIA mentor.
