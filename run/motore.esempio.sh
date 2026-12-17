# Il motore linguistico di ftrun: `source motore.esempio.sh`.
# Dentro non c'è nessuna chiave: la chiave sta in un file fuori dal repository.
# Perché questi valori e non altri: docs/motore.md

export FTRUN_LLM_URL=https://integrate.api.nvidia.com/v1
export FTRUN_LLM_MODELLO=nvidia/nemotron-3.5-lightning-30b-a3b
export FTRUN_LLM_CHIAVE_FILE=~/.chiave_nvidia

# Il modello che usiamo ragiona ad alta voce: senza questi due si ferma a meta' ragionamento
# (gettoni) o scade il tempo (secondi). Con un modello che risponde e basta non servono.
export FTRUN_LLM_GETTONI=8000
export FTRUN_LLM_SECONDI=300

# Per far girare un modello in casa, al posto delle prime due righe:
#     export FTRUN_LLM_URL=http://localhost:8000/v1
#     export FTRUN_LLM_MODELLO=<quello che il server ha caricato>
# Niente chiave, e cadono i limiti su cosa puo' uscire: da casa non esce niente.
