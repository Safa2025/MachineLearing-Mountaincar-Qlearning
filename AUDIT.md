# Audit final indépendant — Projet 3 : Q-Learning tabulaire sur MountainCar-v0

Audit refait le 2026-12-26 à partir des fichiers réels et de commandes relancées (Gymnasium 1.4.0, Python 3.14.7, Windows 11). Versions précédentes : `_archive/pre_audit_final/AUDIT_ancien.md`, `AUDIT_v2.md`.

## 1. Tableau d'audit

| ID | Contrôle | Statut | Preuve |
|----|----------|--------|--------|
| A1 | Faits du code Gymnasium installé | OK | `gymnasium/envs/classic_control/mountain_car.py` 1.4.0 : position [−1,2 ; 0,6] (l. 109–110), vitesse ±0,07 (l. 111), objectif 0,5 et `goal_velocity`=0 (l. 112–113), `Discrete(3)` (l. 129), terminaison position ≥ 0,5 et vitesse ≥ goal_velocity (l. 145–146), récompense −1 (l. 148), départ `(-0.6, -0.4)` (l. 165) ; `envs/__init__.py` l. 35–38 : `max_episode_steps=200`, `reward_threshold=-110` |
| A1 | Incohérence de la documentation | OK | Docstring l. 74 « [-0.6 , -0.4] » contre l. 93 « default low=-0.6, high=-0.5 » ; signalée dans le rapport (section 3) |
| A2 | Mêmes valeurs dans le rapport, le PPT et le README | OK | Rapport section 3, diapositive 6, README « Faits vérifiés dans le code Gymnasium 1.4.0 » |
| A3 | Valeurs reprises de l'article | OK | N = 12 et 144 états × 3 actions (p. 3), bornes (p. 2–3), −110 (p. 3), Bellman (éq. 1, p. 3), 1,5 jour sur i7 (p. 3), Tableaux II et III (p. 4) ; Tableau 1 du rapport comparé ligne par ligne avec l'image du Tableau II : identique |
| B1 | Structure du projet | OK | `src/` (6 modules), `notebooks/`, `results/`, `report/`, `presentation/`, `requirements.txt` épinglé (13 paquets `==`) |
| B2 | Q-learning off-policy, terminated et truncated | OK | `src/q_learning.py` l. 79–86 : cible = r si `terminated`, sinon r + γ·max Q(s') (bootstrap conservé en cas de troncature) ; tests dédiés |
| B3 | Discrétisation et bornes exactes | OK | `np.digitize` sur N−1 seuils ; tests sur les bornes exactes et sur des observations aléatoires dans [0, N−1] |
| B4 | Décroissance de ε et α | OK | `src/q_learning.py` l. 21–27 : max(min, min(1, 1 − log10((t+1)/decay))) ; même formule dans le rapport (section 4.4) |
| B5 | Reproductibilité | OK | `set_global_seed`, `env.reset(seed=seed*100003+ep)`, 5 graines, aucun chemin absolu (recherche `rg` sans résultat) |
| B6 | Tests, scripts et notebook | OK | `pytest` : 15 passed ; train, evaluate, `experiments --quick`, plots : OK ; notebook exécuté par nbconvert : 9 cellules [1…9], 0 erreur |
| B7 | Sensibilité à N, balayages, baseline aléatoire, SARSA | OK | `results/summary.csv` : 16 configurations (N ∈ {8, 12, 20, 40}, α, γ, decay, ε, SARSA), baseline −200 dans `meta.json`, `results/long/` |
| B8 | Qualité du code | CORRIGÉ | `ruff check` : « All checks passed! » ; `make_canva_version.py` réécrit (docstrings, typage) |
| C1 | Chiffres retrouvés dans `results/` | CORRIGÉ | Vérification automatique : PPT 67/67 ; PDF 283 nombres, seul « 1,5 » hors `results/` (1,5 jour, attribué à l'article p. 3). « 41,5 s » sans source remplacé par 100,6–864,0 s (colonne `seconds` de `runs.csv`) |
| C2 | Métriques et critères de convergence | OK | Récompense par épisode et moyenne glissante (Fig. 3), épisodes, réussite, pas moyens, écart-type sur 5 graines ; critères explicites (section 6.2) |
| C3 | Figures à jour | OK | 9 images du PPTX identiques octet pour octet (MD5) aux fichiers de `results/figures/` |
| C4 | Comparaison honnête avec l'article | OK | Sections 7.8–7.9 et diapositive 16 : écarts expliqués, trois erreurs de l'article signalées |
| D1 | PDF et noms des membres | OK | 22 pages ; page de garde : 6 noms correctement orthographiés |
| D2 | 9 sections dans l'ordre et annexes | OK | Signets du PDF : 1 à 9, puis annexes A à C |
| D3 | Figures et tableaux numérotés et cités | OK | Figures 1–16 et tableaux 1–9 cités ; aucun « ?? » |
| D4 | Références réelles et citées | OK | [1]–[17] citées ; DOI 10.1109/MysuruCon55714.2022.9972352, Watkins & Dayan, Sutton & Barto, Brockman et al., gymnasium.farama.org présents |
| D5 | Français formel | OK | Relecture lors des corrections ; termes techniques conservés |
| D6 | Marqueurs oubliés | OK | 0 « TODO », « lorem », « XXX » ou « À COMPLÉTER » dans le PDF |
| E1 | Template, polices, navigation FR, animations | CORRIGÉ | Oswald et Montserrat (plus Barlow, police du template pour les noms) ; 19 transitions ; navigation FR aussi dans les mises en page 2 à 9 |
| E2 | Traces du template | CORRIGÉ | XML : 0 « Ethics », « Rain », « reallygreatsite », « Resource », « Credits », « Lorem » ; « HOME/ABOUT/SERVICE » (8 mises en page) traduits |
| E3 | Structure demandée et notes | OK | 19 diapositives numérotées couvrant les 12 rubriques ; notes en français sur 19/19 |
| E4 | Rendu visuel | PARTIEL | Rendu des 19 diapositives avec PowerPoint : aucun débordement. LibreOffice absent : NON VÉRIFIÉ avec LibreOffice |
| E5 | Cohérence des chiffres avec le rapport | OK | Mêmes valeurs issues de `summary.csv` (vérification C1) |
| F1 | VALIDATION_S13.md | OK | 28 lignes, 633 mots (environ une page), 6 thèmes et 10 questions-réponses |
| F2 | Contenu de `submission/` | OK | PDF, `code/` (src, tests, notebook, scripts), PPTX, PPTX Canva (ajout demandé), README.md, REFERENCES.md ; le template reste dans `code/` car il est nécessaire pour régénérer la présentation |
| F3 | Reproduction depuis zéro | OK | Copie dans %TEMP%, venv neuf, `pip install -r requirements.txt`, `pip check` OK, 15 tests, train, evaluate (−155,55 ; 100 %), `--quick` (75 s), plots : « FIN 0 » |
| F4 | TODO.md | OK | Aucun marqueur restant (rôles et répartition retirés à la demande de l'équipe) |

## 2. Points restants

1. Confirmer le nom de l'encadrante (« Setti Ghada »).
2. E4 avec LibreOffice : NON VÉRIFIÉ (logiciel absent) ; vérifié avec PowerPoint.
3. Dans Canva, réappliquer les animations avec « Animer ».