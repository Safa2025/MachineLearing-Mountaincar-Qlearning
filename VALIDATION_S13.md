# Validation — Semaine 13 : fiche de synthèse

**Projet 3 — Q-Learning tabulaire sur MountainCar-v0** · Machine Learning avancé · Équipe : Jelassi Safa, Heni Mohamed Aziz, Kerkeni Mohamed Nassim, Belarbi Mohamed Aziz, Abbes Yasmine, Mabrouk Aya.

## 1. Sujet et objectifs
Apprendre à une voiture sous-motorisée à atteindre le drapeau (MountainCar-v0) par Q-learning tabulaire sur un état continu discrétisé. Objectifs : reproduire l'article de référence, mesurer rigoureusement (multi-graines), comparer à une baseline aléatoire et à SARSA, analyser l'effet des hyperparamètres et de la discrétisation.

## 2. Article et contributions
Chavali et al., IEEE MysuruCon 2022 (DOI 10.1109/MysuruCon55714.2022.9972352) : Q-learning + grille 12 × 12 (144 états × 3 actions), étude de 4 hyperparamètres (α 0,008 → 0,05 ; γ 0,99 → 0,55 ; decay 100 → 10 ; ε 0,01 → 0,1), meilleur score −108 (seuil −110). Limites : score non défini, une seule exécution, décroissance non formalisée, Tableau III qualitatif, 1,5 jour de calcul.

## 3. Environnement
Gymnasium 1.4.0 : état (position ∈ [−1,2 ; 0,6], vitesse ∈ [−0,07 ; 0,07]), 3 actions, −1 par pas, fin si position ≥ 0,5 et vitesse ≥ 0 (terminated) ou 200 pas (truncated), départ uniforme dans [−0,6 ; −0,4] avec vitesse nulle, seuil −110.

## 4. Méthodologie et algorithmes
- MDP (S, A, P, R, γ), équation d'optimalité de Bellman.
- Q-learning : Q(s,a) ← Q(s,a) + α [r + γ·max Q(s',a') − Q(s,a)] ; pas de bootstrap si terminated, bootstrap conservé si truncated.
- ε-greedy ; ε_t et α_t = max(min, min(1, 1 − log10((t+1)/decay))).
- Discrétisation uniforme N × N (np.digitize), N = 12 par défaut ; SARSA comme comparaison.

## 5. Plan d'implémentation
`src/env_utils.py` → `q_learning.py` → `train.py` → `evaluate.py` → `experiments.py` → `plots.py` ; tests pytest ; notebook avec mode rapide ; rapport et présentation générés depuis `results/`.

## 6. Stratégie d'évaluation
5 graines par configuration, un facteur à la fois autour de la configuration de l'article (16 configurations, 10 000 épisodes) + expérience longue (30 000 épisodes). Métriques : récompense cumulée, moyenne glissante 100, score glouton sur 100 épisodes, taux de réussite, nombre de pas, convergence (moyenne glissante ≥ −110, plateau à 95 %), temps.

## 7. Questions probables et réponses courtes
1. **Pourquoi discrétiser ?** Le Q-learning tabulaire exige un ensemble fini d'états ; la grille N × N rend la table finie (N² × 3 valeurs).
2. **Pourquoi N = 12 ?** Choix de l'article ; nos essais montrent que 8 est trop grossier et que 40 manque de données (9 % de réussite).
3. **Q-learning ou SARSA ?** Q-learning est hors politique (cible max), SARSA en politique (cible de l'action jouée). SARSA apprend plus vite ici (−134,6 à 10 000 épisodes), le Q-learning le dépasse à 30 000.
4. **Terminated vs truncated ?** La troncature à 200 pas n'est pas un état terminal du MDP : on garde γ·max Q(s', ·) ; sinon on biaise les valeurs.
5. **Pourquoi γ proche de 1 ?** La fin des pénalités est à ~100–200 pas ; il faut un horizon effectif 1/(1−γ) ≈ 100.
6. **Avez-vous reproduit −108 ?** Pas en moyenne (−160,6 ± 7,9 à 10 000 épisodes ; −145,1 ± 27,2 à 30 000), mais une graine atteint −105,8 en évaluation gloutonne à 30 000 épisodes.
7. **Pourquoi l'écart ?** Score non défini dans l'article, une seule exécution, durée d'entraînement bien plus longue (8 h 46), schéma de décroissance non précisé, Gym vs Gymnasium.
8. **Comment garantissez-vous la reproductibilité ?** Graines fixées partout, versions épinglées, `meta.json`, chiffres du rapport lus dans `results/`.
9. **Que faire ensuite ?** Tile coding, discrétisation adaptative, reward shaping par potentiel, DQN, PPO ; TD3 pour la version continue.
10. **Pourquoi initialiser Q à 0 ?** Avec des récompenses négatives, c'est une initialisation optimiste qui pousse à essayer les actions peu visitées.
