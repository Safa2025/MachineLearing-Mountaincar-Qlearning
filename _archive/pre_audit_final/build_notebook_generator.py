"""Construit notebooks/projet_qlearning_mountaincar.ipynb (exécuté ensuite par nbconvert)."""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md(
        "# Q-learning tabulaire sur MountainCar-v0\n"
        "Projet 3 — Machine Learning avancé. Équipe : Jelassi Safa, Heni Mohamed Aziz, Kerkeni Mohamed Nassim, "
        "Belarbi Mohamed Aziz, Abbes Yasmine, Mabrouk Aya.\n\n"
        "Article de référence : Chavali et al., IEEE MysuruCon 2022 (DOI 10.1109/MysuruCon55714.2022.9972352).\n\n"
        "`QUICK = True` : démonstration rapide (quelques minutes) + lecture des résultats complets déjà produits dans `results/`.\n"
        "`QUICK = False` : relance le protocole complet (80 entraînements de 10 000 épisodes, ~1 h sur 12 cœurs)."
    ),
    code(
        "QUICK = True\n\nimport sys, json, subprocess\nfrom pathlib import Path\n"
        "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "sys.path.insert(0, str(ROOT / 'src'))\n"
        "import numpy as np, pandas as pd, matplotlib.pyplot as plt, gymnasium as gym\n"
        "from IPython.display import Image, display\n"
        "print('gymnasium', gym.__version__, '| numpy', np.__version__)"
    ),
    md(
        "## 1. Environnement\nÉtat continu (position ∈ [-1,2 ; 0,6], vitesse ∈ [-0,07 ; 0,07]), 3 actions, récompense -1 par pas, "
        "fin au drapeau (position ≥ 0,5) ou troncature à 200 pas, seuil de résolution -110."
    ),
    code(
        "from env_utils import make_env\nenv = make_env(0)\nprint(env.observation_space, env.action_space)\n"
        "print('max_episode_steps =', env.spec.max_episode_steps, '| reward_threshold =', env.spec.reward_threshold)\n"
        "obs, _ = env.reset(seed=0); print('état initial :', obs)"
    ),
    md(
        "## 2. Discrétisation N×N\nBinning uniforme avec `np.digitize` : N=12 comme dans l'article → 12×12 = 144 états × 3 actions = 432 valeurs Q."
    ),
    code(
        "from env_utils import make_bins, discretize\nbins = make_bins(12)\n"
        "for o in ([-1.2, -0.07], [-0.5, 0.0], [0.6, 0.07]):\n    print(o, '->', discretize(np.array(o), bins))"
    ),
    md(
        "## 3. Décroissance de ε et α\n`ε_t = max(ε_min, min(1, 1 − log10((t+1)/decay)))`, idem pour α avec α_min."
    ),
    code(
        "from q_learning import log_decay\nfor t in (0, 99, 200, 500, 1000, 5000):\n"
        "    print(t, round(log_decay(t, 0.01, 100), 4), round(log_decay(t, 0.008, 100), 4))"
    ),
    md(
        "## 4. Entraînement de démonstration\nUn agent Q-learning (N=12, α_min=0,05, decay=25, graine 0) : 1 500 épisodes en mode rapide, 10 000 sinon."
    ),
    code(
        "from q_learning import AgentConfig\nfrom train import train\nfrom evaluate import run_greedy, run_random\n"
        "demo = train(AgentConfig(alpha_min=0.05, decay=25), episodes=1500 if QUICK else 10000, seed=0)\n"
        "print(f\"{demo['seconds']:.1f} s ; moyenne des 100 derniers épisodes = {demo['rewards'][-100:].mean():.1f}\")\n"
        "print('glouton :', run_greedy(demo['q'], 20))\nprint('aléatoire :', run_random(20))\n"
        "roll = np.convolve(demo['rewards'], np.ones(100) / 100, mode='valid')\n"
        "plt.figure(figsize=(7, 3.5)); plt.plot(demo['rewards'], alpha=0.3, label='brute'); plt.plot(np.arange(100, 100 + roll.size), roll, label='moy. glissante 100')\n"
        "plt.axhline(-110, ls='--', c='k'); plt.xlabel('Épisode'); plt.ylabel('Récompense cumulée'); plt.legend(); plt.show()"
    ),
    md(
        "## 5. Protocole complet\nEn mode rapide, on lit les résultats déjà calculés par `python src/experiments.py`."
    ),
    code(
        "if not QUICK:\n    subprocess.run([sys.executable, str(ROOT/'src'/'experiments.py')], cwd=ROOT, check=True)\n"
        "    subprocess.run([sys.executable, str(ROOT/'src'/'plots.py')], cwd=ROOT, check=True)\n"
        "R = ROOT / 'results'\nmeta = json.loads((R/'meta.json').read_text(encoding='utf-8'))\n"
        "print({k: meta[k] for k in ('episodes', 'seeds', 'gymnasium', 'random_baseline')})\n"
        "summary = pd.read_csv(R/'summary.csv'); summary"
    ),
    md("### Expérience longue (30 000 épisodes, 3 configurations)"),
    code(
        "long = R / 'long' / 'summary.csv'\npd.read_csv(long) if long.exists() else 'results/long absent : lancer la commande du README'"
    ),
    md(
        "## 6. Figures\nCourbes d'apprentissage (moyenne ± écart-type sur 5 graines), balayages, heatmaps, politique, trajectoire."
    ),
    code(
        "for f in sorted((R/'figures').glob('fig*.png')):\n    print(f.name); display(Image(filename=str(f), width=700))"
    ),
    md(
        "## 7. Lecture rapide\nVoir le rapport (`report/`) pour l'interprétation détaillée et la comparaison avec le Tableau II de l'article."
    ),
    code(
        "best = summary.sort_values('eval_mean', ascending=False).head(5)\n"
        "best[['config', 'eval_mean', 'eval_mean_sd', 'eval_success', 'seeds_reaching_threshold']]"
    ),
]
nb = nbf.v4.new_notebook(
    cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}}
)
nbf.write(nb, Path(__file__).with_name("projet_qlearning_mountaincar.ipynb"))
