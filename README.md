# Classificazione Malato/Sano dalla scrittura a mano — Decision Tree e SVM

Progetto d'esame di **Machine Learning e Intelligenza Artificiale** (Università Kore di Enna) — Gabriele Fiorino.

Il notebook confronta due classificatori, **Decision Tree** e **Support Vector Machine**, nel distinguere soggetti malati da soggetti sani a partire da caratteristiche estratte dalla scrittura a mano, e studia l'effetto di tre strategie di bilanciamento delle classi: **undersampling**, **oversampling** e **concatenazione** dei due.

## Dataset

`AllT02.csv`: 181 soggetti, 50 colonne.

- 44 caratteristiche del tratto di scrittura, ciascuna calcolata sia sui movimenti in aria (suffisso `OA`) sia su quelli su carta (suffisso `OP`): durata, dimensioni, velocità e accelerazione di picco, jerk, inclinazione, pressione della penna, numero di tratti…
- 4 dati anagrafici: `Sex`, `Age`, `Work`, `Instruction`
- `Id` del soggetto e `Label` (0 = sano, 1 = malato): 91 sani e 90 malati

## Cosa fa il notebook

1. **Pulizia**: controllo dei valori nulli e rimozione dei duplicati.
2. **Normalizzazione min-max** di tutte le colonne. Due colonne costanti (`AveragePenPressureMeanOA`, `LoopSurfaceMeanOP`) diventano NaN e vengono eliminate.
3. **Bilanciamento** con `sklearn.utils.resample`:
   - *undersampling* della classe maggioritaria;
   - *oversampling* (con reinserimento) della classe minoritaria;
   - *concatenazione* dei due dataset ottenuti.
4. **Decision Tree** (`DecisionTreeClassifier`, criterio di Gini) su ciascun dataset, con matrice di confusione, report di classificazione e disegno dell'albero tramite Graphviz (`pydotplus`).
5. **SVM** (`SVC` con kernel lineare) sugli stessi tre schemi, dopo standardizzazione con `StandardScaler`.
6. **Confronto** delle metriche (precision, accuracy, recall, F1) con grafici a dispersione e a barre.

## Risultati

Accuratezza sul set di test:

| Bilanciamento | Decision Tree | SVM |
|---|---|---|
| Undersampling | 0,86 | 0,78 |
| Oversampling | 0,85 | 0,86 |
| Concatenazione | 0,92 | 0,90 |

## Come eseguirlo in VS Code

Il notebook è stato verificato in **Visual Studio Code** con Python 3.10.

1. **Installa il necessario**
   - [VS Code](https://code.visualstudio.com/) con le estensioni **Python** e **Jupyter** (Microsoft);
   - **Python 3.10** (per esempio con Anaconda o da python.org);
   - **Graphviz**, il programma `dot` che disegna gli alberi:
     ```bash
     brew install graphviz              # macOS
     sudo apt install graphviz          # Linux
     winget install graphviz            # Windows
     ```
2. **Apri la cartella** del progetto in VS Code (*File → Apri cartella…*).
3. **Installa le librerie** dal terminale di VS Code (*Terminale → Nuovo terminale*), meglio in un ambiente virtuale:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
4. **Apri `esame_ml_ai.ipynb`**, in alto a destra clicca su *Select Kernel* e scegli l'ambiente `.venv` (o il Python 3.10 in cui hai installato le librerie).
5. Clicca su **Run All**.

La seconda cella cerca `dot` nelle cartelle di installazione più comuni (Homebrew, MacPorts, `C:\Program Files\Graphviz\bin`) e stampa dove l'ha trovato: se scrive "NON trovato", Graphviz non è installato.

> **Google Colab:** con le versioni di `pyparsing` preinstallate su Colab, `pydotplus` va in errore (`TypeError: ... ParseResults found`) nelle celle che disegnano l'albero. Per questo il progetto va eseguito in locale con le versioni di `requirements.txt`.

## Struttura

```
├── esame_ml_ai.ipynb                    # notebook con codice, commenti e risultati
├── AllT02.csv                           # dataset
├── requirements.txt                     # librerie e versioni
└── README.md
```

## Limiti noti

- Il bilanciamento viene fatto **prima** della divisione train/test: con l'oversampling e la concatenazione, copie identiche della stessa riga finiscono sia nel training sia nel test, e questo gonfia le metriche.
- La colonna `Id` resta tra le feature. Nel file i soggetti sono ordinati per classe, quindi l'`Id` lascia trapelare l'etichetta.

Una versione successiva dovrebbe dividere train e test prima del ricampionamento e togliere `Id` dalle feature.
