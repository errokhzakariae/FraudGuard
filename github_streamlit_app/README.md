# FraudGuard - Streamlit fraud detection dashboard

Application Streamlit pour scorer des transactions bancaires et afficher un dashboard d'alertes fraude en quasi temps reel.

## Modele utilise

Le modele embarque est le meilleur modele du notebook selon le F1-score:

- Modele: Regression logistique numpy
- Seuil d'alerte par defaut: 0.76
- Accuracy test: 0.9293
- F1 test: 0.217
- ROC AUC test: 0.7545

Le dossier `models/` contient les poids du modele et le fichier `preprocessing.json`, qui conserve les colonnes one-hot, les moyennes, les ecarts types et les metriques.

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Flux temps reel

L'application lit et met a jour le fichier:

```text
data/live_transactions.csv
```

Ce fichier joue le role de flux entrant pour la demo. En production, il peut etre remplace par une ingestion API, Kafka, webhook bancaire, base SQL ou stockage cloud. Le schema attendu est visible dans l'onglet `Contrat de donnees`.

Dans la sidebar, activez `Recevoir des transactions dans le temps` pour simuler un flux continu. A chaque intervalle:

1. l'application genere un nouveau lot de transactions;
2. le modele calcule la probabilite de fraude;
3. les transactions sont ajoutees a `data/live_transactions.csv`;
4. le dashboard se rafraichit et affiche les alertes detectees.

## Fonctionnalites

- Dashboard des transactions scorees.
- Alertes fraude au-dessus du seuil.
- Distribution des scores de risque.
- Ajout manuel d'une transaction.
- Generation de transactions demo.
- Import CSV de lots de transactions.
- Seuil d'alerte ajustable dans la sidebar.
- Flux entrant simule dans le temps avec scoring automatique.

## Structure

```text
streamlit_fraud_app/
  app.py
  model_utils.py
  requirements.txt
  README.md
  data/
    sample_transactions.csv
  models/
    fraud_logistic_model.npz
    preprocessing.json
```

## Note importante

Le dataset est synthetique et la fraude est rare. L'accuracy seule est donc insuffisante: surveiller aussi precision, recall, F1, taux de faux positifs et performance par segments avant tout deploiement reel.
