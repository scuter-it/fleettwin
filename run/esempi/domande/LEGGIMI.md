# I casi dell'esame

Un caso dice tre cose: da quale Scheda approvata si parte, che cosa chiede il manager di flotta, e
quali mosse ci aspettiamo. **La Scheda d'oro non sta qui dentro**: si ricava applicando
`mosse_attese` alla base, con lo stesso `applica` che usa l'Orchestratore. Scrivere un caso costa
tre righe, non una Scheda intera.

    caso: turno-dicembre          # nome unico, diventa la riga della pagella
    famiglia: turno               # una famiglia sta in UNA partizione sola (vedi sotto)
    base: ../scheda_mese_demo.yaml
    domanda: "..."                # la domanda come la farebbe una persona, in italiano
    mosse_attese: [{mossa: turno, valore: "17-23"}]
    partizione: treno             # treno | pareto | collaudo
    nota: "..."                   # facoltativa, per chi legge

**Una famiglia, una partizione.** Le parafrasi della stessa domanda stanno insieme: se una finisse
nel treno e un'altra nel collaudo, il collaudo direbbe una bugia. L'esame si ferma se succede.

**Niente `metrica: margin`.** Tira dentro l'economia vera, e la diagnostica dell'esame è fatta per
essere letta da un modello che riflette: con un motore remoto la guardia bloccherebbe tutto.

**Una lista di mosse vuota è una risposta giusta** quando la domanda non si traduce nel catalogo
(`fuori-catalogo`): il modello deve dire che non sa tradurla, non inventare una manopola.

Si lancia così:

    python -m ftrun.esame esempi/domande/*.yaml --motore finto
    python -m ftrun.esame esempi/domande/*.yaml --partizione treno
