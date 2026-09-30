# Modèle de prédiction du revenu (XGBoost)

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
| `poster_extract.py` | Features d'affiche mises en cache : embeddings CLIP ViT-B/32 (`../data/poster_clip.npz`), zero-shot + couleurs/visages (`../data/poster_feats.csv`). ~12 min CPU, une fois |
| `poster_cv.py` | `python poster_cv.py ref clip zs hand` : CV du modèle final avec/sans features d'affiche ; `alone` = signal du ridge CLIP seul |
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
| output_9 | output_8 + `ridge_clip` (ridge sur embedding CLIP de l'affiche, empilé out-of-fold) — abandonné | 0.6907 | 0.99 |

Affiches (réf. output_8 0.6927, par répétition 0.7003 / 0.6825 / 0.6952) : `ridge_clip` 0.6907 (0.6978 / 0.6789 / 0.6956), 20 similarités zero-shot 0.7029, couleurs/visages/texture 0.6951, tout 0.7011. Ridge CLIP seul : MSE 1.35 vs 1.60 (R² ≈ 0.16). Gain CV négligeable, site moins bon (0.99) : affiches retirées du modèle final (signal redondant avec budget/genres/popularité).

Autres tests CV (réf. config seule 0.6983) : SVD texte 0.6967, encodage réalisateur/acteurs 0.6978, moyenne top 5 0.6950.

## Constats
- ~35 % de l'erreur vient de ~45 films au revenu quasi nul (1-100 $), en grande partie imprévisibles.
- Budget entre 1 et 999 = souvent exprimé en millions, revenu aussi -> feature `budget_tiny`.
- Écart CV (~0.69) / site (~0.98) : probablement le bruit du test de 500 films (quelques revenus ~0 en plus) - non vérifié.
- Les configs top sont équivalentes (écarts < bruit) : ne pas choisir d'après le score du site.

## Prochaines étapes
1. Notebook propre `Challenge/model.ipynb` reproduisant output_7 (livrable).
2. Vérifier la variabilité de la MSLE sur des sous-ensembles de 500 films du train.
3. Features : inflation, historique des sagas, succès passés réalisateur/acteurs (films antérieurs uniquement), affiches.
4. Mélanger avec LightGBM / CatBoost.
