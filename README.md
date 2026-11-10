# math-ml-dl-challenge

Challenge du cours **Mathematics of Machine and Deep Learning Algorithms** (TSE, M2) : prédire le revenu de
500 films. Score = MSLE en log10 sur le [site du challenge](https://edouardpauwels.fr/MLM2DSSS/MLchallenge).

## Contenu

| Fichier | Rôle |
|---|---|
| **`Challenge/final_project.ipynb`** | **Notebook à rendre** : modèle final, prédictions du test, CV (en anglais, autonome) |
| `Challenge/predictions.txt` | Prédictions produites par ce notebook (= output_22 à 0,00015 près en log10) |
| `Challenge/final_project_analysis.ipynb` | Analyse complète (Martin) : tests sur les variables, forêts, aberrants, décomposition du gain |
| `Challenge/exploration_data.ipynb` | Exploration des données (un graphique par variable) |
| `Challenge/src/features.py`, `Challenge/src/model.py` | Même modèle en scripts (utilisés par le notebook d'analyse) |
| `Challenge/output/output_22.txt` | Soumission retenue (site : **0.9301**) |
| `Challenge/output/cv_section7.npz` | Cache de la CV de la section 7 du notebook d'analyse |
| `Challenge/challenge.ipynb` | Notebook d'exemple fourni par le prof (consignes) |

## Lancer le notebook de rendu

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
jupyter notebook Challenge/final_project.ipynb
```

Pour un autre jeu de test : changer `TEST_FEATURES` (et, si on a les vrais revenus, `TEST_REVENUE` pour obtenir la MSLE)
dans la première cellule de code, puis *Run All*. Les données d'entraînement sont téléchargées depuis le site du prof.
Durée ~12 min sur 8 cœurs : ~2,5 min pour le modèle final, ~10 min pour la CV (désactivable avec `RUN_CV = False`).

Les scripts de `src/` redonnent le même modèle (`cd Challenge/src && python model.py`, CV puis prédictions).
Ils redonnent la CV de output_22 (0.6426) et ses prédictions à 0,03 % près : output_22 était passé par un
script de blend qui l'a multiplié (en log) par un poids de 0,99998.

## Modèle

Cible `y = log10(1 + revenu)` avec perte quadratique, soit exactement la métrique du site.

**Hurdle** : `prédiction = p × niveau_junk + (1 − p) × régresseur`
- « junk » = revenu < 1 000 $ (27 films du train, mais ~35 % de l'erreur d'un modèle classique) ;
- `p` = P(junk) = 0,45 × CatBoostClassifier (profondeur 3) + 0,55 × régression logistique sur le taux de junk
  des entités du film (réalisateur, acteurs, producteurs, société, pays, langue, ...) et 7 variables
  (budget nul / minuscule, popularité, année, tailles d'équipe, de casting, nombre de mots-clés) ;
- `niveau_junk` = ridge sur budget minuscule / nul, popularité, année, ajustée sur les films junk ;
- régresseur = moyenne de 3 CatBoostRegressor (1 500 itérations, profondeur 5, l2 40) entraînés sur les films non junk.

Les encodages cible varient avec la graine : chaque prédiction est moyennée sur 3 graines (CV) ou 9 (test).

## Variables

**Sans cible** (calculées sur train + test) :
- budget et popularité en log10, `budget_zero`, `budget_tiny` (budget < 1 000, souvent exprimé en millions) ;
- date : année (dates du siècle corrigées, dont 2 films antérieurs à 1920), mois, jour de la semaine, jour de l'année ;
- `budget_per_year`, `pop_x_budget`, indicateurs collection / site web / pays US ;
- tailles : nombre de genres, sociétés, pays, acteurs, mots-clés, réalisateurs, producteurs, scénaristes, membres d'équipe ;
- présence de 6 métiers (effets visuels, cascades, casting, montage, roman, compositeur) et 19 indicateurs de genre ;
- rang (percentile) de la popularité et du budget parmi les films de la même année ;
- nombre de personnes pour les 15 métiers les plus fréquents ;
- nombre d'autres films du réalisateur, des producteurs, scénaristes, compositeur et chef opérateur.

**Avec cible** (recalculées dans chaque fold, hors-fold sur l'entraînement, donc sans fuite) :
- revenu moyen lissé de la société de production et de la langue ;
- ridge TF-IDF sur mots-clés + résumé + genres, empilée hors-fold ;
- notoriété : résidu moyen (revenu non expliqué par budget / popularité / année) des films de chaque personne,
  pour 9 rôles (3 et 5 premiers acteurs, réalisateur, scénaristes, producteurs, compositeur, chef op., mots-clés, saga).

## Validation et résultats

CV 5 folds × 3 répétitions sur le train. Tous les choix de modèle sont faits sur cette CV, jamais sur le site.

| Modèle | CV | Site |
|---|---|---|
| XGBoost, moyenne de 5 configs + ridge texte | 0.6927 | 0.9804 |
| CatBoost seul, mêmes variables que le modèle final | 0.6560 | — |
| **Hurdle (modèle final, output_22)** | **0.6426** | **0.9301** |

L'écart CV / site vient du test du site, plus dispersé que le train (variance de y 2,2 contre 1,6). Les variables
ont la même distribution dans les deux échantillons (AUC adversariale 0,50). Sur 500 films, le bruit du site est d'environ ± 0,03.

Testés sans gain : LightGBM, XGBoost, SVR, réseaux tabulaires (RealMLP, TabICL), embeddings de texte, affiches (CLIP),
graphes d'acteurs, inflation, saisons, suites, blends de modèles.
