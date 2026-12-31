# MountainCar-v0 : voyage dans le Q-Learning tabulaire

La simulation utilise le réglage de référence de l’article tel que le projet l’a implémenté. C’est une reproduction dans Gymnasium, pas une transcription des scores publiés.

## Voir la voiture atteindre le drapeau

Dans PowerShell, à la racine du projet :

```powershell
Start-Process .\simulation3d\index.html
```

La vue **Montée** démarre automatiquement en boucle, avec une caméra qui suit la voiture. Si le système demande moins de mouvement, appuyer sur Espace pour lancer la lecture. Appuyer sur **S** pour la relancer en grand, ou sur **9** pour suivre simultanément la carte de politique. Le bouton Voyage ouvre le défi : pousser seulement à droite ne suffit pas. La voiture jaune ne reçoit aucune poussée artificielle.

Un double-clic sur `index.html` suffit. La voiture et la route sont dessinées en SVG par défaut, même sans accélération graphique. Le bouton **Vue 3D** ou la touche **G** active Three.js si WebGL 2 est disponible. Les deux vues partagent la même trajectoire et le même pas. Le fichier `MountainCar-Montee.mp4` peut aussi être ouvert directement. Si le navigateur bloque les fichiers locaux :

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory .\simulation3d
```

Ouvrir [la simulation locale](http://127.0.0.1:8000/), puis Ctrl+C dans PowerShell pour arrêter le serveur.

## Commandes

| Touche | Effet |
|---|---|
| 1 à 9, puis 0 | Étapes 1 à 10 |
| Flèches gauche et droite | Étape précédente ou suivante |
| Espace, R | Pause ou reprise, rejouer |
| S | Montée avec le premier départ réussi du lot de test |
| V, C, B | Voyage, course, cerveau |
| L | Départ aléatoire calculé localement avec la table finale |
| F, M | Plein écran, réduction des animations |
| Tab, Maj+Tab, Entrée | Parcourir et activer les commandes |

Sur le curseur, utiliser les flèches, Début ou Fin. Les vues Q, exploration, courbe et cerveau parcourent les huit instantanés réels, sans inventer de tables intermédiaires. Les courbes utilisent les 10 000 points. Dans les autres vues, le curseur change le pas. Le sélecteur de vitesse va de ×0,25 à ×16. Quitter un champ avec Tab pour retrouver les raccourcis.

## Régénérer et contrôler

Depuis la racine du dépôt, avec son environnement Python déjà installé :

```powershell
.\.venv\Scripts\python.exe .\simulation3d\export_data.py
```

Le script relance uniquement Q-Learning REF, graine 0. Il appelle les fonctions du projet et enregistre les branches d’exploration et sept transitions au pas 20. Avant d’écrire, il vérifie par égalité exacte les 10 000 récompenses de `results/curves.npz` et les 432 entrées de `results/qtables/REF_seed0.npy`. Il contrôle aussi la moyenne d’évaluation de `results/runs.csv`. Le dépôt stocke les tables en fichiers NPY séparés, et non dans un fichier q_tables.npz.

`data/sim_data.json` contient l’export numérique. `data/sim_data.js` expose le même objet sans requête fetch, pour autoriser le double-clic. Ne pas modifier ces fichiers séparément. Après régénération, actualiser avec Ctrl+F5.

Pour les tests, utiliser un Python disposant de Playwright et de Google Chrome. Ces outils ne sont pas nécessaires à la présentation :

```powershell
python .\simulation3d\test_simulation.py
```

Le test utilise Chrome sans interface, en mode hors ligne et avec rendu logiciel WebGL. Il vérifie les observations, actions et scores, les étapes et les modes. Les images sont écrites dans `screenshots/`. Ce test ne mesure pas la cadence du processeur graphique du portable.

## Interpréter les résultats

- **Réglage REF** : N = 12, γ = 0,99, α min = 0,008, ε min = 0,01, decay = 100. Pour un épisode e numéroté à partir de 1, chaque taux vaut max(plancher, min(1, 1 − log10(e / 100))). C’est l’interprétation logarithmique explicitée dans `src/agents.py`, et non une formule attribuée aux auteurs. Les variantes de grille, dont N = 20, restent dans le laboratoire.
- **Entraînement** : les retours incluent l’exploration. La moyenne glissante est absente avant la première fenêtre complète de 100 épisodes. Une valeur Q proche de zéro peut correspondre à une action peu testée.
- **Relecture** : l’évaluation gloutonne utilise le premier argmax en cas d’égalité. Un départ réussi est choisi à des fins pédagogiques : le premier succès de la table finale parmi les graines 10 000 à 10 099. Les huit politiques repartent toutes de ce même état. Le fichier conserve aussi les 100 trajectoires finales, y compris les échecs. Le dernier point de chaque trajet est l’observation finale, sans action suivante.
- **Laboratoire** : `results/summary.csv` donne la moyenne des scores gloutons et l’écart-type entre 10 graines, chacune évaluée sur 100 départs. `runs.csv` fournit le numéro de la meilleure graine et `meta.json` la politique aléatoire. Le taux d’arrivée au drapeau ne mesure pas le franchissement du seuil moyen de −110. Les chiffres ne sont pas ceux d’une réplique JavaScript.
- **Direct** : le navigateur tire un nouveau départ uniforme et applique les équations MountainCar avec observations float32. Un échec à 200 pas est possible. Le mode direct ne modifie pas la table. Les relectures ordinaires proviennent de Gymnasium, sans recalcul du score dans la scène.

## Références et fichiers locaux

Article de Chavali et al., IEEE MysuruCon 2022 : [Modelling a Reinforcement Learning Agent for Mountain Car Problem Using Q-Learning With Tabular Discretization](https://doi.org/10.1109/MysuruCon55714.2022.9972352). Le protocole reproduit est décrit dans le README du dépôt et dans `src/env.py`, `src/agents.py` et `src/experiments.py`.

Les fichiers de `js/` séparent la physique, la scène, le scénario, les graphiques et les commandes. Three.js r186, Space Grotesk et IBM Plex Mono sont fournis avec leurs licences dans `vendor/`. Les décors, routes, voitures et effets lumineux sont procéduraux. Aucun service distant n’est appelé pendant la lecture.
