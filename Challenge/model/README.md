# Modèle de prédiction du revenu

Tous les scripts se lancent depuis ce dossier (`cd Challenge/model`). Données lues dans `../data/`.
Cible : `log10(1 + revenue)` avec perte quadratique = exactement la MSLE log10 du site.

## Scripts
| Fichier | Rôle |
|---|---|
| `feats.py` | Chargement + features (budget/popularité en log, date, flags, comptages, genres, métiers) + encodage cible out-of-fold (`TargetEncoder`, `te_features`) |
| `cv.py` | Premiers tests : quelles colonnes encoder (company + language retenus) |
| `tune.py` | Recherche aléatoire de 60 configs XGBoost (5 folds x 3 répétitions). Reprenable : relit `tune.log`. Écrit `best_params.json` (top 10) |
| `predict.py` | `python predict.py <rang> <fichier>` : entraîne la config de rang donné sur tout le train, écrit les prédictions test |
| `ensemble_cv.py` | CV de la moyenne des 5 meilleures configs |
| `extra.py` | `python extra.py svd ridge_text more_te` : tests de features supplémentaires |
| `importance.py` | Importance des variables du modèle final (permutation par variable et par groupe + SHAP) sur les 15 folds -> `importance_vars.csv`, `importance_groups.csv` |
| `final_model.py` | **Modèle final** : moyenne des 5 meilleures configs + feature texte ridge. `python final_model.py ../output/output_N.txt` (ajouter `--skip-cv` pour sauter la CV) |

## Résultats (MSLE log10)
| Fichier | Modèle | CV | Site |
|---|---|---|---|
| output_1 | config n°28 | 0.6965 | 1.0009 |
| output_2 | config n°44 | 0.6981 | 1.0029 |
| output_3 | config n°52 | 0.6984 | 1.0094 |
| output_4 | config n°15 | 0.6990 | 0.9867 |
| output_5 | config n°45 | 0.6992 | 0.9849 |
| output_6 | config n°35 | 0.7000 | 1.0115 |
| output_7 | moyenne top 5 + ridge texte | 0.6943 | 0.9812 |
| **output_8** | **idem + dates corrigées (Birth of a Nation 1915, 20,000 Leagues 1916)** | **0.6927** | **0.9804** |
| output_9 | output_8 + `ridge_clip` (ridge sur embedding CLIP ViT-B/32 de l'affiche, empilé out-of-fold) — abandonné, code supprimé | 0.6907 | 0.99 |
| output_10 | output_8 sans `title_len`, `summary_words`, `lang_en`, `us_only` (feats.py nettoyé) | quick_cv 0.6927 vs 0.6933 | 0.9909 |
| **output_13** | blend v3 : CatBoost (notoriété + équipe + Kaggle) 0.50, hurdle 0.24, autres | 0.6596 * | **0.9537** |
| **output_22** | **modèle v3 seul : hurdle (classifieur junk enrichi) + 3 graines d'encodage** | **0.6426** * | **0.9301** |
| output_23 | même modèle, régresseur moins profond (profondeur 4, border_count 40, l2 30), issu de la recherche locale — non versionné | 0.6407 * | 0.9340 |

\* CV découpée par films (voir « Méthode » plus bas). Les outputs 11-12 et 14-21 sont des étapes intermédiaires non versionnées.

Affiches (réf. output_8 0.6927, par répétition 0.7003 / 0.6825 / 0.6952) : `ridge_clip` 0.6907 (0.6978 / 0.6789 / 0.6956), 20 similarités zero-shot 0.7029, couleurs/visages/texture 0.6951, tout 0.7011. Ridge CLIP seul : MSE 1.35 vs 1.60 (R² ≈ 0.16). Gain CV négligeable, site moins bon (0.99) : affiches retirées du modèle final (signal redondant avec budget/genres/popularité).

Autres tests CV (réf. config seule 0.6983) : SVD texte 0.6967, encodage réalisateur/acteurs 0.6978, moyenne top 5 0.6950.

## Modèle v3 (octobre 2026)
Meilleur modèle actuel (output_22, CV 0.6426). Prédiction en log10 = `p × niveau_junk + (1 − p) × régresseur`, avec « junk » = revenu < 1 000 $ (27 films du train, 35 % de l'erreur).

**Variables ajoutées** (en plus de `feats.py` + encodage company/language + ridge texte)
- Notoriété : encodage cible hors-fold des *résidus* d'une ridge budget/popularité/année (et non du revenu brut), pour 9 rôles (3 et 5 premiers acteurs, réalisateur, scénaristes, producteurs, compositeur, chef op., mots-clés, collection), entités vues une seule fois gardées (min_count 1), lissage m = 20, résidus écrêtés à −2. Gain ≈ −0.011.
- Nombre d'apparitions dans les données (train + test, sans cible) du réalisateur, des producteurs, scénaristes, compositeur, chef op. Gain ≈ −0.006.
- Rang de la popularité et du budget dans l'année, nombre de personnes pour les 15 métiers les plus fréquents. Gain ≈ −0.008.

**Hurdle**
- P(junk) = 0.45 × CatBoostClassifier (profondeur 3, l2 10) + 0.55 × logistique sur le taux de junk par entité (12 rôles, encodage hors-fold) et 7 variables (budget nul / minuscule, popularité, année, tailles d'équipe, de casting, nb de mots-clés).
- Niveau des junk : petite ridge sur budget minuscule / nul, popularité, année (au lieu d'une constante).
- Régresseur : moyenne de 3 CatBoost (1 500 itérations, profondeur 5, l2 40, border_count 48, bagging bayésien 0.5) entraînés sur les films non junk.
- Chaque fold est moyenné sur 3 graines d'encodage (variance des prédictions élevée : 0.0155 entre répétitions).

**Méthode**
- Les blends sont choisis en CV découpée par films. L'ancienne CV « une répétition contre les deux autres » était optimiste d'environ 0.006 (les mêmes films sont dans toutes les répétitions).
- Train et test ont la même distribution de variables (AUC adversariale 0.503) ; l'écart CV / site vient des labels du test du site, plus dispersés (variance 2.2 contre 1.6), et du bruit sur 500 films (± 0.03 entre deux modèles).

**Testé sans gain** : texte (TF-IDF par champ, LSA, embeddings bge / potion), graphes d'acteurs, SVD / kNN des entités, inflation, dates, fenêtres de sortie, suites, budget prédit, catégories natives CatBoost, LightGBM / XGBoost / SVR / RealMLP / TabICL, pondération train / test, hurdle à 3 composantes, empilement de niveau 2, correction EM du taux de junk sur le test (aucun décalage détecté), sous-pondérations, sélection de variables, bagging, pseudo-étiquetage, contraintes de monotonie budget / popularité (0.6555 vs 0.6442), texte natif CatBoost (0.649 à 0.671). Recherche locale (150 configs) arrêtée sur un plateau : gains ≈ 0.001, sous le bruit du site.

## Constats
- ~35 % de l'erreur vient de quelques dizaines de films au revenu quasi nul ; le hurdle est la partie qui a le plus fait progresser le modèle.
- Budget entre 1 et 999 = souvent exprimé en millions, revenu aussi -> feature `budget_tiny`.
- Les configs top sont équivalentes (écarts < bruit) : ne pas choisir d'après le score du site (output_23 meilleur en CV, moins bon sur le site).
- Aucun recalage sur le site (moyenne / variance du test, mélange pondéré par les scores) : ce serait apprendre sur les labels du test.

## Prochaines étapes
1. Script autonome `final_v3.py` reproduisant output_22, puis notebook livrable.
2. Préparer les slides (exploration, variables, hurdle, validation).
