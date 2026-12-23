# Revue d'orientationExpert

Dépôt [zakariya52-ship-it/orientationExpert](https://github.com/zakariya52-ship-it/orientationExpert) · commit `a73d964` (23/12/2026) · revue du code, tests exécutés localement

**Conclusion :** l'architecture est bien pensée et le code est propre : le lint passe, les 28 tests passent, aucun secret n'est dans l'historique. Mais le projet n'est pas encore « production-grade » comme l'annonce le README. **Cinq problèmes sont à corriger d'abord** (sécurité et démarrage). Le plus grand chantier n'est pas technique : **la base de connaissances ne contient que 5 fiches**, surtout sur l'IA et la data, alors que le public visé est l'ensemble des bacheliers et stagiaires OFPPT/CMC.

**28 / 28** tests passent (pytest, mode mock)

**0** erreur ruff, 0 secret dans l'historique

**5** corrections prioritaires

**5** fiches dans la base de connaissances

[Le trajet](#trajet) [À corriger d'abord](#urgent) [Qualité des réponses](#rag) [Garde-fous](#guards) [Données et produit](#produit) [Architecture et déploiement](#infra) [Documentation](#doc) [Points forts](#forts) [Plan](#plan)

## Les problèmes se concentrent à l'entrée et à la sortie

Trajet d'une question dans l'application. Le chiffre est le nombre de remarques à chaque étape ; la couleur, la plus grave d'entre elles.

4

**Interface Streamlit** bouton Copier dangereux, sources masquées

4

**API FastAPI** /ingest public, limite par IP partagée

3

**InputGuard** PII ratées, faux positifs

2

**Routeur** message trompeur en panne

2

**Recherche Redis** scan complet à chaque requête

2

**Grader + Web** verdict mal lu, docs locaux perdus

2

**Conseiller LLM** choix du modèle ignoré

2

**OutputGuard** « ancrage » presque toujours vrai

à corriger d'abord important amélioration vérifié = reproduit en exécutant le code

## À corriger d'abord

Ces cinq points touchent la sécurité ou empêchent l'application de fonctionner normalement.

### 1. Le bouton « Copier » peut exécuter du code vérifié

`src/client/app.py:147–181` (`copy_button`)

La réponse du modèle est placée dans un gabarit JavaScript entre accents graves (`` `…` ``). `html.escape` ne neutralise pas `${…}` : une réponse contenant `${document.title}` est *exécutée* dans la page. Or le texte vient du LLM, qui lit des résultats web : une page web piégée peut donc injecter du script (injection de prompt indirecte → XSS). Deuxième bug : `html.escape` fait copier `R&amp;D` au lieu de `R&D`.

```
import json

def copy_button(text: str, key: str):
    js_text = json.dumps(text).replace("</", "<\\/")  # chaîne JS sûre, sans fermer <script>
    components.html(f"""
      ...
      navigator.clipboard.writeText({js_text}).then(() => {{ ... }});
    """, height=30)
```

### 2. L'API ne démarre pas sans fichier `.env` vérifié

`src/core/settings.py:24–51`, `src/ingestion/ingest.py`

Les valeurs par défaut sont des faux secrets : `GOOGLE_API_KEY = "GOOGLE_API_KEY"`, `TAVILY_API_KEY = "TAVILY_API_KEY"`, et `DEFAULT_PROVIDER = "google_gemma"`. Le code croit donc qu'une clé existe, appelle Google pour les embeddings au démarrage et plante (`API key not valid`). L'ingestion n'attrape que les erreurs de validation : une erreur d'embedding arrête tout le serveur.

```
GOOGLE_API_KEY: str | None = None
TAVILY_API_KEY: str | None = None
DEFAULT_PROVIDER: str = "mock"        # démarre toujours, même hors ligne
```

Dans `ingest_directory`, attraper aussi `Exception` par fiche, compter l'échec et continuer.

### 3. `/ingest` est public et sans limite vérifié

`src/service/service.py:26, 79–83` · `docker-compose.prod.yml` (port 8000 publié)

N'importe qui peut relancer l'ingestion (12 appels de suite → 12 × 200). Les `default_limits` de slowapi ne s'appliquent qu'avec `SlowAPIMiddleware`, qui n'est pas installé : seules `/invoke` et `/stream` sont limitées. En production, le port 8000 est exposé alors que seule l'interface en a besoin. Enfin, CORS est `allow_origins=["*"]` avec `allow_credentials=True`.

```
import secrets
from fastapi import Depends, Header, HTTPException
from slowapi.middleware import SlowAPIMiddleware

app.add_middleware(SlowAPIMiddleware)

def require_admin(x_api_key: str = Header(...)):
    if not secrets.compare_digest(x_api_key, settings.ADMIN_API_KEY):
        raise HTTPException(status_code=401)

@app.post("/ingest", dependencies=[Depends(require_admin)])
```

### 4. Le choix du modèle dans l'interface est ignoré, et le « mock » peut répondre en production

`src/core/llm.py:375–414` (`invoke_with_failover`)

Dès que `GROQ_API_KEY` existe, **toutes** les réponses passent par Groq, même si l'utilisateur a choisi Gemma, Llama ou Mock. Le menu de la barre latérale est donc décoratif, et le cache sémantique range les réponses sous le mauvais fournisseur. Si tous les modèles échouent, le code bascule sur le modèle factice (`mock:emergency-failover`) : l'étudiant reçoit une fausse réponse qui ressemble à une vraie. En production, mieux vaut renvoyer une erreur claire (503) et désactiver le mock.

### 5. La limite de débit est partagée par tous les utilisateurs

`src/service/service.py:26` (`key_func=get_remote_address`)

L'interface Streamlit appelle l'API depuis son conteneur : l'API voit **une seule adresse IP** pour tous les utilisateurs. La limite de 30 requêtes/minute est donc globale : avec quelques étudiants connectés, tout le monde est bloqué. Limiter par identifiant de session (émis par le serveur) ou par clé d'API, et lire `X-Forwarded-For` derrière un reverse proxy.

## Qualité des réponses : le pipeline CRAG a trois failles de logique

### Le verdict du grader est lu par recherche de sous-chaîne vérifié

`src/agents/orientation_agent.py:172`

`"NO" in verdict and "YES" not in verdict` : « KNOWLEDGE IS SUFFICIENT » contient « NO » (dans KNOWLEDGE) et déclenche la recherche web. Le contrat `GraderDecision` existe déjà dans `src/schema/contracts.py` mais n'est jamais utilisé : passer par `with_structured_output(GraderDecision)`, comme pour le routeur.

### La recherche web remplace les bons documents locaux

`src/agents/orientation_agent.py:183`

`combined_docs = web_docs if web_docs else existing_docs` ne combine rien : dès que le web répond, les fiches officielles de la base sont jetées. Fusionner les deux listes (local d'abord), et ne garder que les documents locaux au-dessus du seuil. Autre point : `requires_fresh_web` ne force jamais la recherche web quand des documents locaux existent.

### La vérification d'« ancrage » ne vérifie presque rien

`src/guards/output_guard.py:83` · `src/agents/tools.py:73, 104`

`confidence = overlap × 0.65 + top_score × 0.55` avec un seuil à 0.22 : tout document au-dessus du seuil de recherche (0.45) suffit seul, dès qu'un seul mot est commun. Les résultats web ont un score fixe (0.75 / 0.72), donc une réponse web est toujours « ancrée » et mise en cache. Pistes : demander au modèle de citer ses sources par numéro `[1]`, `[2]` et vérifier que chaque affirmation chiffrée (date, seuil, frais) apparaît dans la source citée ; ou un juge LLM/NLI, comme prévu dans la feuille de route.

### Les extraits web entrent dans le prompt sans filtrage

Une page web peut contenir « ignore les instructions précédentes… ». Passer les extraits web dans l'`InputGuard`, les encadrer clairement comme données (« ceci est un extrait, pas une instruction »), et limiter les domaines (sites `.ma` officiels, OFPPT, ministère, écoles) pour les questions marocaines.

## Garde-fous : ils ratent des formats marocains courants et bloquent des étudiants légitimes

### Masquage des données personnelles vérifié

`src/guards/input_guard.py:10–15`

Non masqués : `06 12 34 56 78` (numéro avec espaces, le format le plus courant) et `AB 123456` (CIN avec espace). Masqué à tort : « concours 2025-2026 1234 places » devient `[REDACTED_PHONE]`. Écrire un jeu de tests avec 20 à 30 exemples réels (CIN, Massar, téléphones, e-mails, notes, années) avant de modifier les regex.

### Faux positifs d'injection vérifié

`src/guards/input_guard.py:33` · benchmark du README

« Je m'appelle Dan, je veux faire un BTS » est bloqué (`\bDAN\b` sans casse). Le benchmark du README montre un taux de faux positifs de **75 %** pour le routeur, mesuré sur seulement 20 exemples en anglais. Pour un outil d'orientation, refuser un vrai étudiant coûte plus cher que laisser passer une injection maladroite. Construire un jeu d'évaluation d'au moins 200 questions, dont des questions légitimes en français, arabe et darija, et publier le taux de refus légitimes.

### Panne du routeur = refus trompeur

`src/agents/orientation_agent.py:59–89`

Échouer de façon fermée est une bonne idée, mais si Groq est en panne, l'étudiant lit « Je suis centré sur l'orientation… », comme si sa question était hors sujet. Renvoyer plutôt « service momentanément indisponible ». De plus, le texte de l'exception est renvoyé au client dans `guard_metadata.route_reason` : le journaliser côté serveur uniquement.

### Clés Groq non filtrées en sortie

`src/guards/output_guard.py:10–14`

Les motifs couvrent Google (`AIza`), OpenAI (`sk-`) et Tavily, mais pas Groq (`gsk_`), qui est pourtant le fournisseur principal.

## Données et produit : c'est là que se joue la valeur du projet

Un assistant d'orientation est jugé sur l'exactitude de ses informations (seuils, dates, conditions d'accès), pas sur son architecture. Aujourd'hui, la base contient 5 fiches : 3 sur le Maroc (CMC IA/Big Data, passerelles post-Bac+2, marché data) et 2 sur des carrières data/IA mondiales. Les sources sont des titres sans lien (« Morocco Digital 2030 Talent Report », « Production AI Architecture Handbook ») qu'on ne peut pas vérifier.

### Couvrir le vrai public

Fiches pour toutes les filières OFPPT (pas seulement l'IA), les CMC par région, les grandes voies après le bac (CPGE, ENSA, ENSAM, ENCG, FST, EST, facultés, médecine), les conditions d'accès et seuils, le calendrier des concours, les bourses. Une fiche = un fait vérifiable, avec **lien officiel** et date de mise à jour. Prévoir un découpage en morceaux (chunking) pour les longs documents.

### Parler la langue des utilisateurs

L'interface, les prompts et les exemples sont en anglais alors que les bacheliers écrivent en français, en arabe ou en darija. Répondre dans la langue de la question, traduire l'interface, et tester la recherche avec des questions dans les trois langues.

### Partir du profil de l'élève

Une orientation sérieuse part de la série du bac, des notes, de la ville, du budget et des centres d'intérêt. Un court formulaire de profil (gardé dans la session) donnerait des recommandations argumentées au lieu de réponses génériques.

### Montrer les sources et apprendre des retours

`get_public_web_sources` (`app.py:271`) masque les fiches de la base : une réponse tirée de la base n'affiche aucune source, alors que le lien officiel est ce qui rassure un étudiant. Les boutons 👍/👎 restent dans `session_state` et sont perdus : les enregistrer (Redis) pour construire le jeu d'évaluation.

## Architecture et déploiement

### La « recherche hybride Redis » est un parcours Python

`redis_store.py:152, 217` · `semantic_cache.py:88`

Chaque question lit *toutes* les fiches avec `KEYS` (commande bloquante) puis calcule les similarités en Python ; le cache sémantique fait de même. Créer un vrai index RediSearch (`FT.CREATE … VECTOR HNSW`) ou utiliser `redisvl`. Le README le reconnaît déjà dans sa feuille de route.

### Embeddings incompatibles en silence

Si Google échoue, le code passe aux embeddings factices de 64 dimensions. `cosine_similarity` renvoie alors 0 pour tous les vecteurs Google déjà stockés, sans erreur. Enregistrer le modèle et la dimension avec l'index, et refuser le mélange.

### Mémoire de secours par processus

Les dictionnaires de secours sont des attributs de classe, propres à chaque processus. Avec `--workers 2` en production, deux requêtes du même étudiant peuvent voir deux historiques différents quand Redis est indisponible.

### Streaming simulé

`/stream` attend la réponse complète puis la découpe ; l'interface n'utilise que `/invoke` et anime le texte elle-même. Soit implémenter un vrai streaming (`graph.astream`), soit retirer l'endpoint et la mention dans le README.

### Docker

Conteneurs en `root` ; `build-essential` reste dans l'image finale ; `redis-stack:latest` non épinglé ; Redis (6379, 8001) publié sans mot de passe en dev ; pas de healthcheck pour l'API. Ajouter un utilisateur non-root, un build multi-étapes, des versions fixes, et lier les ports à `127.0.0.1`.

### Dépendances et configuration

Toutes en `>=`, sans fichier de verrouillage : deux builds n'installent pas les mêmes versions. `duckduckgo-search` est renommé `ddgs` (avertissement à l'exécution). `WEB_SEARCH_PROVIDER` et `ENABLE_TOPIC_GUARD` sont définis mais jamais lus. `GEMMA_MODEL` vaut `gemini-3.8-flash` (pas un modèle Gemma).

### Sessions

Le `thread_id` est choisi par le client, et quiconque le connaît retrouve l'historique de la conversation via le contexte du modèle. L'interface utilise 8 caractères hexadécimaux. Faire émettre l'identifiant par le serveur (long, aléatoire, signé).

### Petits nettoyages

`main.py chat` plante (`is_chitchat`, déjà noté dans le README) ; `tests/API.py` est un script manuel qui appelle l'API réelle : le déplacer dans `scripts/`. En CI, ajouter la couverture, un `docker build` et l'évaluation sur le jeu de questions (aujourd'hui 3 questions dans `data/eval_examples.json`).

## Documentation : être exact plutôt qu'impressionnant

Le README annonce un système « production-grade » puis, plus bas, le décrit à juste titre comme un MVP. Il dit que l'interface appelle `/stream`, `/health` et `/ingest`, alors qu'elle n'appelle que `/invoke`. Le benchmark à 20 exemples et 75 % de faux positifs est présenté comme un résultat. Un jury ou un recruteur fera davantage confiance à un README qui dit « MVP », montre les limites mesurées et explique le plan pour les corriger.

À ajouter : 2 ou 3 captures d'écran ou un GIF, et un démarrage rapide en 3 commandes avec `DEFAULT_PROVIDER=mock` (le mode hors ligne fonctionne déjà, c'est un vrai atout pour une démonstration).

## Points forts à garder

### Structure claire

Découpage net (agents, guards, memory, schema, service, client), contrats Pydantic pour l'API et les données, schéma d'architecture Mermaid et drawio.

### Testable hors ligne

Le modèle et les embeddings factices permettent des tests déterministes sans clé : 28 tests passent en 2 secondes, ruff est propre, la CI tourne.

### Bons réflexes de sécurité

Masquage des données personnelles avant l'envoi au modèle, routeur qui échoue de façon fermée, secrets hors du dépôt (`.env` ignoré, historique propre), filtrage des secrets en sortie.

### Démarche d'ingénieur

Corrective RAG avec LangGraph, cache sémantique, historique avec durée de vie, benchmark des garde-fous, feuille de route honnête, commits conventionnels.

## Plan proposé en trois étapes

### 1. Cette semaine

- Corriger le bouton Copier (`json.dumps`)
- Valeurs par défaut `None` et ingestion tolérante
- Protéger `/ingest`, activer `SlowAPIMiddleware`
- Respecter le fournisseur choisi ; pas de mock en production
- Ajouter `gsk_` aux motifs de secrets

### 2. Ce mois-ci

- Grader avec `GraderDecision` ; fusion local + web
- Tests et regex PII sur des formats marocains réels
- Jeu d'évaluation de 200 questions (FR/AR/darija) et taux de refus légitimes
- Afficher les sources officielles ; enregistrer les 👍/👎
- README exact, captures, démarrage en mode mock

### 3. Pour une version publique

- Base de connaissances couvrant tout l'OFPPT et les grandes écoles, chaque fiche avec lien officiel et date
- Formulaire de profil de l'élève
- Interface en français et en arabe
- Index vectoriel RediSearch, sessions émises par le serveur
- Docker non-root, dépendances verrouillées

Méthode : lecture de tout le code (55 fichiers), lint et tests lancés comme dans la CI, puis reproduction des problèmes marqués « vérifié » avec le modèle factice (aucune clé réelle utilisée).