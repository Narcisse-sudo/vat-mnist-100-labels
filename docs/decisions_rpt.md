# Version principale de RPT

**Décision.** Pour la comparaison finale, la version principale de RPT est :

| Réseau | Version principale | Config | Réglages |
|---|---|---|---|
| MLP | version courte | `configs/rpt_mlp_iter.yaml` | ε = 5, 7 000 itérations |
| CNN | version longue, grille de ε élargie | `configs/rpt_cnn_large.yaml` | ε = 20, 67 878 itérations |

`rpt_mlp` (version longue, 67 878 itérations) est testé aussi et présenté comme variante, à côté de la version principale. La config `rpt_cnn.yaml` d'origine (grille de ε jusqu'à 8) n'est pas testée.

**Justification.**
- *MLP :* sur les courbes de validation de la recherche de `rpt_mlp`, la perte se dégrade quand l'entraînement se prolonge. ε et le nombre d'itérations sont donc lus sur ces courbes (entropie croisée moyenne des 5 blocs, lissée sur 5 évaluations). Aucune nouvelle recherche n'a été faite.
- *CNN :* ε = 8, bord de la grille d'origine, ne permettait pas de conclure. La grille élargie (12, 16, 20) a été explorée jusqu'à ce que l'erreur de validation soit nulle sur les 5 blocs, ce qui est le cas à ε = 20. À ce ε, la courbe de validation est stable jusqu'à la fin de l'entraînement : il n'y a donc pas de version courte pour le CNN.

**Résultats de validation du MLP** (moyenne des 5 blocs, graine 0) :

| Version | ε | Itérations | CE de validation | Erreur de validation |
|---|---|---|---|---|
| courte (`rpt_mlp_iter`) | 5 | 7 000 | 0,1460 | 5 % |
| longue (`rpt_mlp`) | 0,5 | 67 878 | 0,9714 | 29 % |

Pour la version courte, la CE est le minimum de la courbe de validation lissée sur 5 évaluations (pas 7 000) et l'erreur est lue au même pas. Pour la version longue, ce sont les valeurs en fin d'entraînement.

**Règles à partir de cette note.**
1. Aucun réglage n'est modifié après cette note. La phase 2 du MLP est terminée : `sup_mlp_deformations` garde les déformations fortes et un dropout de 0,5 (CE de validation : 0,1844, contre 0,2091 pour les moyennes et 0,5815 pour les faibles).
2. Le test est lancé une seule fois, par une seule personne, après une copie du dossier de résultats.
3. Les tableaux du rapport présentent la version principale de RPT. L'autre version du MLP apparaît à part, jamais à sa place.

**Limites.**
- CNN : ε = 20 est au bord de la grille explorée (12, 16, 20).
- MLP : la version courte est lue sur les courbes de validation, sans validation croisée de confirmation. Son score de validation est sans doute un peu optimiste.
