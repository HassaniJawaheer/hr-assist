# HR Assist

> **Assistant RH fondé sur la recherche documentaire et la génération de réponses sourcées.**

## **Description**

HR Assist aide les employés à trouver des informations dans la documentation RH de leur organisation.

## **Architecture**

Le projet prend uniquement en charge les PDF. Le texte est extrait page par page, puis regroupé par document. Si un document dépasse le budget de tokens, il est découpé selon les titres de sections repérés, puis en unités plus petites si nécessaire. La taille des passages respecte les limites des modèles de vectorisation et de reranking. Un passage peut couvrir plusieurs pages, dont les références sont conservées.

La recherche combine une recherche lexicale et une recherche vectorielle. Les résultats sont fusionnés, puis reclassés selon leur pertinence pour la question. Un seuil et un nombre maximal de passages déterminent le contexte transmis au modèle génératif.

| Rôle | Modèle ou bibliothèque |
| --- | --- |
| Recherche lexicale | `rank-bm25` |
| Embeddings, sur CPU | `intfloat/multilingual-e5-small` |
| Reranking, sur CPU | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Génération, via OVHcloud AI Endpoints | `Qwen3.5-397B-A17B` |

## **Installation**

Prérequis : **Python 3.11**, sous Linux, et une clé OVHcloud AI Endpoints pour la génération.

Depuis la racine du projet, créer l’environnement et installer les dépendances sans avoir à activer l’environnement dans le terminal :

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Renseigner la clé dans le champ `LLM_API_KEY` du fichier `.env` :

```dotenv
LLM_API_KEY=votre_cle_ovhcloud
```

## **Lancer l’API**

Démarrer l’application :

```bash
.venv/bin/python -m uvicorn hr_assist.api:app --host 127.0.0.1 --port 8000
```

Au démarrage, l’API réutilise l’index compatible ou le reconstruit s’il est absent ou incompatible. Pour construire l’index sans lancer l’API, notamment avant une évaluation :

```bash
.venv/bin/python -m hr_assist.ingest
```

Cette commande est également nécessaire après modification du contenu d’un PDF sous le même nom. L’index est enregistré dans `artifacts/`.

Ouvrir [Swagger](http://127.0.0.1:8000/docs) pour tester `POST /ask`, ou envoyer une requête depuis un autre terminal :

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Je souhaite travailler à domicile : où trouver le formulaire de télétravail prévu par la fiche interne et quelle attestation dois-je fournir pour le domicile ?"}'
```

La réponse :

```json
{
  "status": "answered",
  "answer": "Le formulaire de demande de télétravail est disponible sur l'intranet. Pour le télétravail au domicile, vous devez fournir une attestation de conformité des installations aux spécifications techniques.",
  "sources": [
    {
      "document": "Fiche RH fictive 1 — Télétravail",
      "document_name": "Fiche_RH_01_Teletravail.pdf",
      "page": 1
    },
    {
      "document": "LE TELETRAVAIL DANS LA FONCTION PUBLIQUE — TERRITORIALE",
      "document_name": "teletravail-fpt.pdf",
      "page": 8
    }
  ]
}
```

## **Calibration et évaluation**

J’ai d’abord évalué la recherche documentaire et réglé la sélection des passages. L’objectif est de vérifier qu’à partir d’une question, le système retrouve les informations nécessaires pour y répondre.

### Données utilisées

J’ai complété les quatre PDF fournis avec deux documents recherchés en ligne : [teletravail-fpt.pdf](data/teletravail-fpt.pdf) et [temps-travail-cgfp.pdf](data/temps-travail-cgfp.pdf).

À partir de ce corpus, j’ai demandé à **GPT-6.2 Sol, avec un niveau de raisonnement élevé**, de produire des questions et leurs extraits de référence. J’ai constitué deux jeux distincts : **20 questions de calibration et 20 questions d’évaluation**.

Chaque jeu contient :

- **15 questions répondables** : les documents contiennent les informations nécessaires pour y répondre.
- **5 questions non répondables** : la réponse est absente des documents.

Chaque question comporte un identifiant, son texte, un indicateur `answerable` et une liste `gold_spans` contenant les références à retrouver.

Un **gold span** contient une information nécessaire pour répondre à la question. Il est décrit par trois champs : `document_name` (le PDF), `page` (le numéro de page) et `text` (le texte de l’extrait).

Dans `gold_spans`, cet extrait peut apparaître de deux façons :

- **Directement dans la liste** : cet extrait précis doit être couvert par les chunks récupérés.
- **Dans un groupe `alternatives`** : plusieurs extraits sont acceptés pour une même information nécessaire. Couvrir un seul des extraits de ce groupe suffit.

Pour une question non répondable, `answerable` vaut `false` et `gold_spans` est vide.

Exemple issu de [calibration.json](datasets/calibration.json) :

```json
{
  "question_id": "CAL001",
  "question": "Je souhaite travailler à domicile : où trouver le formulaire de télétravail prévu par la fiche interne et quelle attestation dois-je fournir pour le domicile ?",
  "answerable": true,
  "gold_spans": [
    {
      "document_name": "Fiche_RH_01_Teletravail.pdf",
      "page": 1,
      "text": "la fiche de demande de télétravail disponible sur l’intranet"
    },
    {
      "alternatives": [
        {
          "document_name": "teletravail-fpt.pdf",
          "page": 8,
          "text": "Attestation de conformité des installations aux spécifications techniques (en cas de télétravail au domicile)."
        },
        {
          "document_name": "teletravail-fpt.pdf",
          "page": 9,
          "text": "l’agent doit joindre à sa demande une attestation de conformité des installations aux spécifications techniques"
        }
      ]
    }
  ]
}
```

Le jeu de calibration sert à mesurer une première fois les performances de la recherche documentaire et à choisir deux paramètres : le seuil du reranker et le nombre maximal de chunks retenus avant envoi au modèle génératif (Top-K). Une fois ces paramètres fixés, je réalise une évaluation finale de la recherche documentaire sur le jeu [evaluation.json](datasets/evaluation.json).

### Calibration

**Premier passage : récupérer les chunks et enregistrer leurs scores.**

Pour chaque question du jeu de calibration, la recherche lexicale et la recherche vectorielle retiennent chacune leurs 10 meilleurs chunks. La fusion conserve 10 candidats, que le reranker reclasse en attribuant un score à chaque couple question–chunk.

À chacune de ces étapes, je mesure la **Complete Coverage** et le **Gold Span Recall** pour les 1, 3, 5 et 10 premiers chunks, ainsi que le **MRR** du classement.

Une première sélection applique un **seuil de reranking de −1** : seuls les chunks dont le score est supérieur ou égal à −1 sont admissibles, puis les **3 meilleurs au maximum** sont retenus. Les 10 candidats rerankés et leurs scores sont sauvegardés **avant ce filtrage**, y compris ceux rejetés par le seuil −1.

```bash
RERANK_THRESHOLD=-1 RERANK_TOP_K=3 .venv/bin/python -m evaluation \
  --calibration-dataset datasets/calibration.json \
  --evaluation-dataset datasets/evaluation.json \
  --split calibration \
  --output result/calibration-01.json
```

**Deuxième passage : comparer les seuils à partir des scores enregistrés.**

Les scores de toutes les questions sont regroupés, triés et dédupliqués. Chaque score distinct devient un seuil candidat ; une valeur juste supérieure au score maximal est ajoutée pour tester le cas où aucun chunk ne passe.

Pour chaque seuil, la sélection est rejouée sur **tout le jeu de calibration**, avec un maximum de 3 chunks par question, puis les indicateurs sont recalculés.

```bash
.venv/bin/python -m evaluation.calibrate \
  --report result/calibration-01.json \
  --top-k 3 \
  --output result/seuils-01.json
```

Pour comparer les seuils, le script calcule une note : **(2 × taux de couverture complète des questions répondables + taux d’abstention correcte sur les questions non répondables) / 3**. Une abstention correcte signifie qu’aucun chunk n’est retenu pour une question dont la réponse est absente des documents.

Le script recommande **−0.6306381821632385**. Cependant, les résultats de calibration montrent qu’au seuil **−2.9519202709198**, le rappel des références atteint **93,3 % contre 83,3 %**, et la couverture complète **14/15 contre 12/15**, avec Top-K = 3. En contrepartie, l’abstention correcte passe de 5/5 à 3/5 questions sans réponse.

Pour privilégier la récupération des informations nécessaires, je retiens finalement **−3**, un arrondi moins strict de ce seuil, après examen des résultats d’évaluation. À −3, les limites de **3, 4, 5, 6 et 10 chunks** donnent la même couverture sur la calibration ; je conserve **Top-K = 3**.

```bash
.venv/bin/python -m evaluation.calibrate \
  --report result/calibration-01.json \
  --thresholds -3 \
  --top-k 3 4 5 6 10 \
  --output result/comparaison-top-k-couverture-02.json
```

### Évaluation

Après la comparaison des Top-K, reporter les paramètres retenus dans `.env` :

```dotenv
RERANK_THRESHOLD=-3
RERANK_TOP_K=3
```

Le script ne modifie pas `.env` automatiquement. Lancer ensuite l’évaluation avec ces paramètres :

```bash
.venv/bin/python -m evaluation \
  --calibration-dataset datasets/calibration.json \
  --evaluation-dataset datasets/evaluation.json \
  --split evaluation \
  --output result/evaluation-finale-02.json
```

## **Résultats de la recherche documentaire**

Résultats sur les **15 questions répondables du jeu d’évaluation**, avec **seuil −3 et Top-K = 3** :

| Indicateur | Résultat après sélection (`selected`) |
| --- | ---: |
| Complete Coverage@3 | 86,7 % (13/15) |
| Gold Span Recall@3 | 93,3 % |
| MRR | 0,956 |

- **Complete Coverage@K** : proportion de questions dont toutes les preuves attendues sont couvertes par l’union des chunks retenus.
- **Gold Span Recall@K** : proportion des preuves attendues entièrement couvertes, calculée par question puis moyennée.
- **MRR** : moyenne de l’inverse du rang du premier chunk qui couvre seul au moins une référence complète ; zéro si aucun ne la couvre seul.

## **Évaluation du LLM**

Sur les mêmes 20 questions d’évaluation, j’ai collecté les réponses et les passages transmis au LLM. GPT-6-Luna a jugé la fidélité aux passages, la complétude, les citations et les abstentions.

- **100 % de réussite sur les 16 réponses évaluables** selon le modèle juge : 14 réponses satisfaisantes avec citations correctes et 2 abstentions justifiées.
- **3 questions sans appel au LLM** : aucun passage retenu, les scores de reranking étant tous inférieurs au seuil −3.
- **1 sortie rejetée par la validation** (EVAL015) : la réponse brute et la cause précise n’ont pas été conservées, ce qui limite le diagnostic.

Les trois cas sans appel et l’échec de validation sont exclus du taux de réussite.

## **Périmètre et limites**

- **Périmètre** : mesures du retriever et revue des réponses du LLM par un modèle juge, sans validation humaine indépendante.
- **Ajustement après évaluation** : le seuil a été modifié après consultation de ce jeu ; les résultats ne constituent donc plus une évaluation indépendante du réglage final.
- **Volume limité** : 20 questions de calibration et 20 d’évaluation, insuffisantes pour généraliser les résultats.
- **Qualité des annotations** : les données générées avec ChatGPT n’ont pas fait l’objet d’une vérification poussée.

**Modèle génératif**

J’ai choisi Qwen pour ses capacités multilingues, notamment pour répondre en français. Son éditeur rapporte **92,6 sur IFEval** (suivi des consignes) et **88,5 sur MMMLU** (connaissances multilingues). [Benchmarks officiels](https://huggingface.co/Qwen/Qwen3.5-397B-A17B#benchmark-results).
