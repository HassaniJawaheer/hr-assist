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
  -d '{"question": "Combien de jours de congés annuels pour un salarié travaillant cinq jours par semaine ?"}'
```

La réponse contient `status`, `answer` et `sources`.

## **Calibration et évaluation**

Pour mesurer les performances de l’application, je me suis concentré sur la recherche documentaire et le réglage de la sélection des passages. L’objectif est de vérifier qu’à partir d’une question, le système retrouve les informations nécessaires pour y répondre.

### Données utilisées

J’ai complété les quatre PDF fournis avec deux documents recherchés en ligne : [teletravail-fpt.pdf](data/teletravail-fpt.pdf) et [temps-travail-cgfp.pdf](data/temps-travail-cgfp.pdf).

À partir de ce corpus, j’ai demandé à **GPT-6.2 Sol** de produire des questions et leurs extraits de référence. J’ai constitué deux jeux distincts : **20 questions de calibration et 20 questions d’évaluation**.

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

Pour comparer les seuils, le script calcule une note : **(taux de couverture complète des questions répondables + taux d’abstention correcte sur les questions non répondables) / 2**. Une abstention correcte signifie qu’aucun chunk n’est retenu pour une question dont la réponse est absente des documents.

Mon choix privilégie la couverture : **je retiens le seuil −3**, qui couvre entièrement **14 questions répondables sur 15**, contre 12 avec −1. Aucun des seuils testés ne dépasse 14/15 avec les candidats enregistrés.

En contrepartie, ce filtrage moins strict peut conserver des passages moins pertinents : des chunks sont notamment retenus pour **2 des 5 questions sans réponse documentaire**. J’accepte ce compromis pour éviter d’écarter des informations nécessaires. Le modèle génératif reçoit pour consigne de répondre uniquement à partir des passages fournis et de signaler toute information manquante nécessaire à la réponse.

Au seuil −3, j’ai également comparé les limites de **3, 4, 5, 6 et 10 chunks** : la couverture complète reste identique sur ce jeu. Je conserve donc **Top-K = 3**. Cette comparaison peut être reproduite ainsi :

```bash
.venv/bin/python -m evaluation.calibrate \
  --report result/calibration-01.json \
  --thresholds -3 \
  --top-k 3 4 5 6 10 \
  --output result/comparaison-top-k-01.json
```

### Évaluation

Après avoir fixé les paramètres :

```bash
RERANK_THRESHOLD=-3 RERANK_TOP_K=3 .venv/bin/python -m evaluation \
  --calibration-dataset datasets/calibration.json \
  --evaluation-dataset datasets/evaluation.json \
  --split evaluation \
  --output result/evaluation-finale-01.json
```

## **Résultats**

Résultats sur les **15 questions répondables du jeu d’évaluation** :

| Indicateur | Résultat après sélection |
| --- | ---: |
| Complete Coverage@3 | 86,7 % (13/15) |
| Gold Span Recall@3 | 93,3 % |
| MRR | 0,956 |

- **Complete Coverage@K** : proportion de questions dont toutes les preuves attendues sont couvertes par l’union des chunks retenus.
- **Gold Span Recall@K** : proportion des preuves attendues entièrement couvertes, calculée par question puis moyennée.
- **MRR** : moyenne de l’inverse du rang du premier chunk qui couvre seul au moins une référence complète ; zéro si aucun ne la couvre seul.

## **Périmètre et limites**

- **Périmètre** : la calibration et l’évaluation portent sur le retriever : recherche lexicale, recherche vectorielle, fusion, reranking et sélection des passages.
- **Volume limité** : 20 questions de calibration et 20 d’évaluation, insuffisantes pour généraliser les résultats.
- **Qualité des annotations** : les données générées avec ChatGPT n’ont pas fait l’objet d’une vérification poussée.

**Modèle génératif**

J’ai choisi Qwen pour ses capacités multilingues, notamment pour répondre en français. Son éditeur rapporte **92,6 sur IFEval** (suivi des consignes) et **88,5 sur MMMLU** (connaissances multilingues). La génération n’a pas été évaluée dans HR Assist. [Benchmarks officiels](https://huggingface.co/Qwen/Qwen3.5-397B-A17B#benchmark-results).
