# math-ml-dl-challenge

Challenge du cours **Mathematics of Machine and Deep Learning Algorithms** (TSE, M2) : prédire le revenu de
500 films à partir de 2 000 films d'entraînement. Score = MSLE en log10.

Équipe **Back to the features** : Anteo PERSYN, Martin FOURNIER (M2 D3S).

## Rendu

| Fichier | Rôle |
|---|---|
| **`Challenge/Back_to_the_features_notebook.ipynb`** | **Notebook rendu** : modèle final, prédictions du test, validation croisée (autonome, en anglais) |
| `Challenge/predictions.txt` | Prédictions du test produites par ce notebook |
| `Challenge/final_project_analysis.ipynb` | Analyse détaillée : exploration, nettoyage, choix des variables et du modèle |
| `Challenge/src/` | Code du modèle final en modules Python (`features.py`, `model.py`), utilisé par la section 7 de l'analyse |
| `Challenge/challenge.ipynb` | Consignes et notebook d'exemple du prof |
| `Back_to_the_features_slides.pdf` | Slides de la soutenance (en anglais) |

## Lancer le notebook

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
jupyter notebook Challenge/Back_to_the_features_notebook.ipynb
```

Pour évaluer sur un autre jeu de test : dans la première cellule de code, mettre le chemin ou l'URL des variables
dans `TEST_FEATURES` (et celui des vrais revenus dans `TEST_REVENUE` pour obtenir la MSLE), puis *Run All*.
Les données d'entraînement sont téléchargées depuis le site du prof. Les prédictions sont écrites dans `predictions.txt`.

La validation croisée de la section 7 ne sert qu'à documenter le choix du modèle (elle n'utilise que le train) : elle est désactivée par défaut et ses
résultats sont écrits dans le notebook ; `RUN_CV = True` la relance (~10 min de plus).
Seule bibliothèque hors pile scientifique standard : `catboost`.

## Modèle

Cible `y = log10(1 + revenu)` avec perte quadratique, soit exactement la métrique du challenge.

**Hurdle** : `prédiction = p × niveau_junk + (1 − p) × régresseur`
- « junk » = revenu < 1 000 $ (27 films du train, mais ~35 % de l'erreur d'un modèle classique) ;
- `p` = P(junk) = 0,45 × CatBoostClassifier + 0,55 × régression logistique sur le taux de junk des entités du film
  (réalisateur, acteurs, producteurs, société, pays, langue, ...) et quelques variables (budget nul / minuscule,
  popularité, année, tailles d'équipe et de casting, nombre de mots-clés) ;
- `niveau_junk` = ridge sur budget minuscule / nul, popularité, année, ajustée sur les films junk ;
- régresseur = moyenne de 3 CatBoostRegressor (1 500 itérations, profondeur 5, l2 40) entraînés sur les films non junk.

Les encodages cible dépendent de la graine : la prédiction finale est moyennée sur 9 graines.

## Variables

**Sans cible** (calculées sur train + test) :
- budget et popularité en log10, `budget_zero`, `budget_tiny` (budget < 1 000, souvent exprimé en millions) ;
- date : année, mois, jour de la semaine, jour de l'année ;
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

## Validation

Validation croisée 5 folds × 3 répétitions sur le train (section 7 du notebook, `RUN_CV = True` pour la relancer). Les écarts entre modèles sont testés
avec le t-test corrigé de Nadeau–Bengio, qui tient compte du recouvrement des folds.

| Modèle | MSLE (CV) |
|---|---|
| Ridge « jouet » du notebook d'exemple | 8.089 |
| Ridge sur nos variables | 0.732 |
| **Hurdle (modèle final)** | **0.643** |

Le hurdle bat la ridge de 0,090 ± 0,019 (p = 3·10⁻⁴).
