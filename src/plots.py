"""Figures produites à partir des fichiers de résultats (aucune donnée n'est simulée ici).

Exemples
--------
    python src/plots.py                         # lit results/, écrit results/figures/
    python src/plots.py --results results_quick

Toutes les courbes d'apprentissage sont des moyennes glissantes sur 100 épisodes ;
le trait est la moyenne entre graines et la bande l'écart-type entre graines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from agents import evaluate_greedy, log_decay  # noqa: E402
from env import (  # noqa: E402
    ACTION_NAMES,
    GOAL_POSITION,
    POS_MAX,
    POS_MIN,
    START_HIGH,
    START_LOW,
    VEL_MAX,
    VEL_MIN,
)
from experiments import THRESHOLD, WINDOW, rolling  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
        "savefig.dpi": 170,
    }
)
REF_COLOR = "#3B1366"
COLORS = ["#1BA3D6", "#E07A1F", "#2E9E5B", "#C2334D", "#8C6BB1"]
ACTION_CMAP = ListedColormap(["#1f77b4", "#d9d9d9", "#ff7f0e"])
YLIM = (-205, -90)
Y_ROLL = "Récompense cumulée (moyenne glissante, 100 épisodes)"

# groupe -> (configurations, libellés, titre) ; la référence est toujours tracée en premier
GROUPS: dict[str, tuple[list[str], list[str], str]] = {
    "alpha": (
        ["REF", "alpha_0.05", "alpha_0.1", "alpha_0.2"],
        ["α_min = 0,008 (réf.)", "α_min = 0,05", "α_min = 0,1", "α_min = 0,2"],
        "Effet du taux d'apprentissage plancher α_min",
    ),
    "gamma": (
        ["REF", "gamma_0.9", "gamma_0.75", "gamma_0.55"],
        ["γ = 0,99 (réf.)", "γ = 0,9", "γ = 0,75", "γ = 0,55"],
        "Effet du facteur d'actualisation γ",
    ),
    "decay": (
        ["REF", "decay_50", "decay_25", "decay_10"],
        ["decay = 100 (réf.)", "decay = 50", "decay = 25", "decay = 10"],
        "Effet de la décroissance commune de ε et α (decay)",
    ),
    "ablation": (
        ["REF", "decay_10", "epsdecay_10", "alphadecay_10"],
        ["decay = 100 (réf.)", "ε et α : decay = 10", "ε seul : decay = 10", "α seul : decay = 10"],
        "Décroissance rapide de ε seul ou de α seul",
    ),
    "epsilon": (
        ["REF", "eps_0.05", "eps_0.1"],
        ["ε_min = 0,01 (réf.)", "ε_min = 0,05", "ε_min = 0,1"],
        "Effet du taux d'exploration plancher ε_min",
    ),
    "bins": (
        ["REF", "N_10", "N_20", "N_40"],
        ["N = 12 (réf.)", "N = 10", "N = 20", "N = 40"],
        "Sensibilité à la discrétisation N × N",
    ),
}
LABELS = {
    "REF": "Référence",
    "alpha_0.05": "α_min = 0,05",
    "alpha_0.1": "α_min = 0,1",
    "alpha_0.2": "α_min = 0,2",
    "gamma_0.9": "γ = 0,9",
    "gamma_0.75": "γ = 0,75",
    "gamma_0.55": "γ = 0,55",
    "decay_50": "decay = 50",
    "decay_25": "decay = 25",
    "decay_10": "decay = 10",
    "epsdecay_10": "ε seul : 10",
    "alphadecay_10": "α seul : 10",
    "eps_0.05": "ε_min = 0,05",
    "eps_0.1": "ε_min = 0,1",
    "N_10": "N = 10",
    "N_20": "N = 20",
    "N_40": "N = 40",
    "SARSA": "SARSA",
    "SARSA_alpha_0.05": "SARSA, α_min = 0,05",
}


def band(ax, returns: np.ndarray, label: str, color: str, lw: float = 1.5, step: int = 1) -> None:
    """Trace la moyenne glissante : moyenne (trait) ± écart-type (bande) entre graines."""
    rolled = np.array([rolling(r) for r in returns])
    mean, sd = rolled.mean(axis=0), rolled.std(axis=0)
    x = np.arange(WINDOW, WINDOW + mean.size)
    sl = slice(None, None, step)
    ax.plot(x[sl], mean[sl], label=label, lw=lw, color=color)
    ax.fill_between(x[sl], (mean - sd)[sl], (mean + sd)[sl], alpha=0.16, color=color, lw=0)


def threshold_line(ax) -> None:
    """Ligne horizontale du seuil de résolution (-110)."""
    ax.axhline(THRESHOLD, color="k", ls="--", lw=1, label="seuil −110")


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def has(curves, *names: str) -> bool:
    """Vrai si toutes les configurations demandées sont présentes dans les résultats."""
    return all(f"{n}__returns" in curves for n in names)


def fig_environment(fig_dir: Path) -> None:
    """Schéma de MountainCar-v0 : profil sin(3x), zone de départ, drapeau et actions."""
    xs = np.linspace(POS_MIN, POS_MAX, 300)
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    ax.plot(xs, np.sin(3 * xs), color="k", lw=1.8)
    start = np.linspace(START_LOW, START_HIGH, 40)
    ax.fill_between(
        start,
        np.sin(3 * start) - 0.07,
        np.sin(3 * start) + 0.07,
        color=COLORS[0],
        alpha=0.55,
        label="zone de départ : x ∈ [−0,6 ; −0,4], v = 0",
    )
    gy = np.sin(3 * GOAL_POSITION)
    ax.plot([GOAL_POSITION] * 2, [gy, gy + 0.38], color="k", lw=1.5)
    ax.fill(
        [GOAL_POSITION, GOAL_POSITION + 0.1, GOAL_POSITION],
        [gy + 0.38, gy + 0.30, gy + 0.22],
        color=COLORS[3],
        label="drapeau : x = 0,5",
    )
    cx, cy = -0.5, np.sin(-1.5) + 0.1
    ax.plot(cx, cy, "s", ms=11, color=REF_COLOR, label="voiture", zorder=4)
    arrow = {"arrowstyle": "->", "color": REF_COLOR, "lw": 1.6}
    ax.annotate("", (cx - 0.3, cy + 0.2), (cx - 0.05, cy + 0.2), arrowprops=arrow)
    ax.annotate("", (cx + 0.3, cy + 0.2), (cx + 0.05, cy + 0.2), arrowprops=arrow)
    ax.text(cx - 0.33, cy + 0.28, "action 0", ha="center", fontsize=8, color=REF_COLOR)
    ax.text(cx + 0.33, cy + 0.28, "action 2", ha="center", fontsize=8, color=REF_COLOR)
    ax.text(cx, cy + 0.28, "action 1", ha="center", fontsize=8, color=REF_COLOR)
    ax.axvline(POS_MIN, color="0.5", ls=":", lw=1)
    ax.text(POS_MIN + 0.02, -0.95, "x = −1,2 (butée)", fontsize=8, color="0.3")
    ax.set(
        xlabel="Position x",
        ylabel="Hauteur : sin(3x)",
        xlim=(POS_MIN - 0.05, POS_MAX + 0.08),
        ylim=(-1.2, 1.45),
    )
    ax.set_title("MountainCar-v0 : la voiture doit prendre de l'élan pour atteindre le drapeau")
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    save(fig, fig_dir / "fig00_environnement.png")


def fig_reference(curves, fig_dir: Path, n_seeds: int) -> None:
    """Récompense cumulée par épisode et moyenne glissante de la configuration de référence."""
    raw = curves["REF__returns"]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(
        np.arange(1, raw.shape[1] + 1),
        raw[0],
        color="0.55",
        lw=0.3,
        alpha=0.5,
        label="par épisode (graine 0)",
    )
    band(ax, raw, f"moyenne glissante : moyenne ± écart-type ({n_seeds} graines)", REF_COLOR)
    threshold_line(ax)
    ax.set(xlabel="Épisode", ylabel="Récompense cumulée", ylim=YLIM)
    ax.set_title("Q-Learning, configuration de référence (N = 12)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, fig_dir / "fig01_courbe_reference.png")


def fig_groups(curves, fig_dir: Path) -> None:
    """Une figure de courbes d'apprentissage par hyperparamètre étudié."""
    for k, (group, (names, labels, title)) in enumerate(GROUPS.items(), start=2):
        names_ok = [n for n in names if has(curves, n)]
        if len(names_ok) < 2:
            continue
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        other = iter(COLORS)
        for name, label in zip(names, labels):
            if name in names_ok:
                band(ax, curves[f"{name}__returns"], label, REF_COLOR if name == "REF" else next(other))
        threshold_line(ax)
        ax.set(xlabel="Épisode", ylabel=Y_ROLL, ylim=YLIM, title=title)
        ax.legend(fontsize=8, loc="lower right")
        save(fig, fig_dir / f"fig{k:02d}_{group}.png")


def fig_algo(curves, fig_dir: Path) -> None:
    """Q-Learning et SARSA avec les mêmes hyperparamètres (deux réglages de α_min)."""
    pairs = [
        ("REF", "SARSA", "α_min = 0,008 (référence)"),
        ("alpha_0.05", "SARSA_alpha_0.05", "α_min = 0,05"),
    ]
    pairs = [p for p in pairs if has(curves, p[0], p[1])]
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 4.1), sharey=True, squeeze=False)
    for ax, (ql, sarsa, title) in zip(axes[0], pairs):
        band(ax, curves[f"{ql}__returns"], "Q-Learning (hors politique)", REF_COLOR)
        band(ax, curves[f"{sarsa}__returns"], "SARSA (en politique)", COLORS[1])
        threshold_line(ax)
        ax.set(xlabel="Épisode", ylim=YLIM, title=title)
        ax.legend(fontsize=8, loc="lower right")
    axes[0][0].set_ylabel(Y_ROLL)
    save(fig, fig_dir / "fig08_algo.png")


def fig_scores(runs: pd.DataFrame, summary: pd.DataFrame, random_mean: float, fig_dir: Path) -> None:
    """Score glouton final de chaque configuration : moyenne ± écart-type et valeur de chaque graine."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for x, (_, row) in enumerate(summary.iterrows()):
        color = REF_COLOR if row.config == "REF" else COLORS[0]
        ax.bar(x, row.eval_mean + 200, bottom=-200, color=color, alpha=0.75, width=0.7)
        ax.errorbar(x, row.eval_mean, yerr=row.eval_mean_sd, color="k", capsize=3, lw=1)
        pts = runs.loc[runs.config == row.config, "eval_mean"].to_numpy()
        ax.scatter(
            np.full(pts.size, x) + np.linspace(-0.2, 0.2, pts.size), pts, s=9, color="k", alpha=0.55, zorder=3
        )
    threshold_line(ax)
    ax.axhline(random_mean, color="0.4", ls=":", lw=1.2, label=f"politique aléatoire ({random_mean:.0f})")
    ax.set_xticks(
        range(len(summary)), [LABELS.get(c, c) for c in summary.config], rotation=45, ha="right", fontsize=8
    )
    ax.set(ylim=(-205, -95), ylabel="Retour glouton moyen (100 épisodes)")
    ax.set_title("Évaluation gloutonne finale : moyenne ± écart-type entre graines (points : chaque graine)")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    save(fig, fig_dir / "fig09_scores_configs.png")


def fig_effects(runs: pd.DataFrame, fig_dir: Path) -> None:
    """Score glouton final en fonction de la valeur de chaque hyperparamètre."""
    panels = [
        ("alpha_min", "α_min", ["REF", "alpha_0.05", "alpha_0.1", "alpha_0.2"], True),
        ("gamma", "γ", ["gamma_0.55", "gamma_0.75", "gamma_0.9", "REF"], False),
        ("decay", "decay (ε et α)", ["decay_10", "decay_25", "decay_50", "REF"], True),
        ("epsilon_min", "ε_min", ["REF", "eps_0.05", "eps_0.1"], False),
        ("n_bins", "N (cases par dimension)", ["N_10", "REF", "N_20", "N_40"], True),
    ]
    present = set(runs.config)
    fig, axes = plt.subplots(1, len(panels), figsize=(13.5, 3.5), sharey=True)
    for ax, (column, label, names, logx) in zip(axes, panels):
        names = [n for n in names if n in present]
        xs = [float(runs.loc[runs.config == n, column].iloc[0]) for n in names]
        means = [runs.loc[runs.config == n, "eval_mean"].mean() for n in names]
        sds = [runs.loc[runs.config == n, "eval_mean"].std() for n in names]
        for x, n in zip(xs, names):
            pts = runs.loc[runs.config == n, "eval_mean"].to_numpy()
            ax.scatter(np.full(pts.size, x), pts, s=10, color="0.5", alpha=0.6, zorder=2)
        ax.errorbar(xs, means, yerr=sds, color=REF_COLOR, marker="o", ms=5, capsize=3, lw=1.4, zorder=3)
        ref_x = float(runs.loc[runs.config == "REF", column].iloc[0])
        ax.axvline(ref_x, color=COLORS[0], lw=1, ls=":")
        threshold_line(ax)
        if logx:
            ax.set_xscale("log")
        ax.set_xticks(xs, [f"{x:g}".replace(".", ",") for x in xs])
        ax.minorticks_off()
        ax.set(xlabel=label, ylim=(-205, -95))
    axes[0].set_ylabel("Retour glouton moyen")
    fig.suptitle(
        "Effet de chaque hyperparamètre (moyenne ± écart-type ; points : graines ; pointillé : référence)",
        fontsize=10,
    )
    save(fig, fig_dir / "fig10_effet_hyperparametres.png")


def fig_schedules(fig_dir: Path, episodes: int) -> None:
    """Évolution de ε_t et de α_t selon le paramètre de décroissance."""
    t = np.arange(episodes)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for decay, color in zip((100, 50, 25, 10), [REF_COLOR, *COLORS]):
        axes[0].plot(t + 1, [log_decay(k, 0.01, decay) for k in t], label=f"decay = {decay}", color=color)
        axes[1].plot(t + 1, [log_decay(k, 0.008, decay) for k in t], label=f"decay = {decay}", color=color)
    for ax, name in zip(axes, ("ε_t (plancher ε_min = 0,01)", "α_t (plancher α_min = 0,008)")):
        ax.set_xscale("log")
        ax.set(xlabel="Épisode t (échelle logarithmique)", title=name)
        ax.legend(fontsize=8)
    fig.suptitle("Décroissance : max(min, min(1, 1 − log10((t + 1) / decay)))", fontsize=10)
    save(fig, fig_dir / "fig11_decroissance_eps_alpha.png")


def fig_q(q: np.ndarray, path: Path, label: str) -> None:
    """Carte de max_a Q(s, a) et carte de la politique gloutonne dans le plan (position, vitesse)."""
    extent = [POS_MIN, POS_MAX, VEL_MIN, VEL_MAX]
    visited = np.abs(q).sum(axis=-1).T > 0
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    values = np.where(visited, q.max(axis=-1).T, np.nan)
    im = axes[0].imshow(values, origin="lower", extent=extent, aspect="auto", cmap="magma")
    fig.colorbar(im, ax=axes[0]).set_label("max_a Q(s, a)")
    axes[0].set_title(f"Valeur max_a Q(s, a) : {label}", fontsize=10)
    policy = np.where(visited, q.argmax(axis=-1).T, np.nan)
    im2 = axes[1].imshow(
        policy, origin="lower", extent=extent, aspect="auto", cmap=ACTION_CMAP, vmin=-0.5, vmax=2.5
    )
    fig.colorbar(im2, ax=axes[1], ticks=[0, 1, 2]).ax.set_yticklabels(ACTION_NAMES)
    axes[1].set_title(f"Politique gloutonne : {label}", fontsize=10)
    for ax in axes:
        ax.set(xlabel="Position", ylabel="Vitesse")
        ax.grid(False)
        ax.axvline(GOAL_POSITION, color="w" if ax is axes[0] else "k", ls="--", lw=0.9)
        ax.axhline(0.0, color="w" if ax is axes[0] else "k", ls=":", lw=0.6)
    save(fig, path)


def fig_trajectory(q: np.ndarray, fig_dir: Path, label: str) -> list:
    """Trajectoire d'un épisode glouton dans le plan de phase et position au cours du temps."""
    traj = evaluate_greedy(q, 1, record=True)["trajectory"]
    pos, vel, act = map(np.array, zip(*traj))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    sc = axes[0].scatter(pos, vel, c=act, cmap=ACTION_CMAP, s=12, vmin=-0.5, vmax=2.5, zorder=3)
    axes[0].plot(pos, vel, color="0.5", lw=0.6)
    axes[0].axvline(GOAL_POSITION, color="k", ls="--", lw=0.8)
    axes[0].set(xlabel="Position", ylabel="Vitesse", title="Trajectoire dans le plan de phase")
    fig.colorbar(sc, ax=axes[0], ticks=[0, 1, 2]).ax.set_yticklabels(ACTION_NAMES)
    axes[1].plot(pos, color=REF_COLOR, label="position")
    axes[1].axhline(GOAL_POSITION, color="k", ls="--", lw=0.8, label="drapeau (0,5)")
    axes[1].set(
        xlabel="Pas de temps", ylabel="Position", title=f"Épisode glouton de {len(pos)} pas : {label}"
    )
    axes[1].legend(fontsize=8)
    save(fig, fig_dir / "fig14_trajectoire.png")
    return traj


def gif_agent(traj: list, fig_dir: Path) -> None:
    """Animation de l'épisode glouton (dessin matplotlib, sans pygame)."""
    xs = np.linspace(POS_MIN, POS_MAX, 200)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(xs, np.sin(3 * xs), "k")
    ax.plot([GOAL_POSITION] * 2, [np.sin(3 * GOAL_POSITION), np.sin(3 * GOAL_POSITION) + 0.3], "r")
    (car,) = ax.plot([], [], "o", color=COLORS[0], ms=10)
    txt = ax.text(-1.15, 1.05, "", fontsize=9)
    ax.set_ylim(-1.2, 1.3)
    ax.grid(False)
    ax.set_title("Agent glouton sur MountainCar-v0")

    def update(k: int):
        x = traj[k][0]
        car.set_data([x], [np.sin(3 * x)])
        txt.set_text(f"pas {k}, action {traj[k][2]}")
        return car, txt

    FuncAnimation(fig, update, frames=range(0, len(traj), 2), blit=True).save(
        fig_dir / "agent.gif", writer=PillowWriter(fps=20)
    )
    plt.close(fig)


def fig_eval_curves(curves, fig_dir: Path, eval_episodes: int) -> None:
    """Retour de la politique gloutonne mesuré périodiquement pendant l'entraînement."""
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    wanted = [
        ("REF", "Q-Learning (référence)"),
        ("alpha_0.05", "Q-Learning, α_min = 0,05"),
        ("SARSA", "SARSA"),
    ]
    for (name, label), color in zip(wanted, [REF_COLOR, *COLORS]):
        if not has(curves, name) or curves[f"{name}__evals"].size == 0:
            continue
        ev = curves[f"{name}__evals"]
        mean, sd = ev[..., 1].mean(axis=0), ev[..., 1].std(axis=0)
        ax.plot(ev[0, :, 0], mean, label=label, color=color, marker="o", ms=3, lw=1.3)
        ax.fill_between(ev[0, :, 0], mean - sd, mean + sd, color=color, alpha=0.14, lw=0)
    threshold_line(ax)
    ax.set(xlabel="Épisode", ylabel="Retour glouton moyen", ylim=YLIM)
    ax.set_title(f"Politique gloutonne évaluée pendant l'entraînement ({eval_episodes} épisodes par mesure)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, fig_dir / "fig15_evaluation_gloutonne.png")


def fig_success(curves, fig_dir: Path) -> None:
    """Taux de réussite (drapeau atteint) pendant l'entraînement, moyenne glissante."""
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    wanted = [
        ("REF", "Q-Learning (référence)"),
        ("alpha_0.05", "Q-Learning, α_min = 0,05"),
        ("SARSA", "SARSA"),
        ("N_40", "N = 40"),
    ]
    for (name, label), color in zip(wanted, [REF_COLOR, *COLORS]):
        if not has(curves, name):
            continue
        rolled = np.array([rolling(s.astype(float)) for s in curves[f"{name}__success"]])
        x = np.arange(WINDOW, WINDOW + rolled.shape[1])
        mean, sd = rolled.mean(axis=0), rolled.std(axis=0)
        ax.plot(x, 100 * mean, label=label, color=color, lw=1.4)
        ax.fill_between(x, 100 * (mean - sd), 100 * np.minimum(1, mean + sd), color=color, alpha=0.12, lw=0)
    ax.set(xlabel="Épisode", ylabel="Taux de réussite (%, moyenne glissante 100)", ylim=(-3, 103))
    ax.set_title("Proportion d'épisodes d'entraînement atteignant le drapeau")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, fig_dir / "fig16_taux_reussite.png")


def fig_long(long_dir: Path, fig_dir: Path) -> None:
    """Expérience longue : courbes d'entraînement et évaluations gloutonnes."""
    if not (long_dir / "curves.npz").exists():
        return
    curves = np.load(long_dir / "curves.npz")
    meta = json.loads((long_dir / "meta.json").read_text(encoding="utf-8"))
    wanted = [
        ("REF", "Q-Learning (référence)"),
        ("alpha_0.05", "Q-Learning, α_min = 0,05"),
        ("SARSA", "SARSA"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    step = max(1, meta["protocol"]["episodes"] // 2000)
    for (name, label), color in zip(wanted, [REF_COLOR, *COLORS]):
        if not has(curves, name):
            continue
        band(axes[0], curves[f"{name}__returns"], label, color, lw=1.2, step=step)
        ev = curves[f"{name}__evals"]
        mean, sd = ev[..., 1].mean(axis=0), ev[..., 1].std(axis=0)
        axes[1].plot(ev[0, :, 0], mean, label=label, color=color, marker="o", ms=3, lw=1.3)
        axes[1].fill_between(ev[0, :, 0], mean - sd, mean + sd, color=color, alpha=0.14, lw=0)
    for ax, title in zip(
        axes,
        ("Entraînement (moyenne glissante, 100 épisodes)", "Politique gloutonne (évaluations périodiques)"),
    ):
        threshold_line(ax)
        ax.set(xlabel="Épisode", ylim=YLIM, title=title)
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("Récompense cumulée")
    save(fig, fig_dir / "fig17_entrainement_long.png")


def pick_runs(runs: pd.DataFrame) -> tuple[int, str, int]:
    """Graine représentative de REF (score médian) et meilleure exécution (config, graine)."""
    ref = runs[runs.config == "REF"].sort_values("eval_mean")
    ref_seed = int(ref.iloc[(len(ref) - 1) // 2].seed)
    best = runs.sort_values("eval_mean").iloc[-1]
    return ref_seed, str(best.config), int(best.seed)


def main() -> None:
    """Génère toutes les figures du dossier de résultats."""
    ap = argparse.ArgumentParser(description="Génère les figures à partir d'un dossier de résultats.")
    ap.add_argument("--results", default="results", help="dossier produit par experiments.py")
    res_dir = Path(ap.parse_args().results)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    curves = np.load(res_dir / "curves.npz")
    summary = pd.read_csv(res_dir / "summary.csv")
    runs = pd.read_csv(res_dir / "runs.csv")
    meta = json.loads((res_dir / "meta.json").read_text(encoding="utf-8"))
    protocol = meta["protocol"]
    fig_environment(fig_dir)
    fig_reference(curves, fig_dir, protocol["seeds"])
    fig_groups(curves, fig_dir)
    fig_algo(curves, fig_dir)
    fig_scores(runs, summary, meta["random_baseline"]["mean"], fig_dir)
    fig_effects(runs, fig_dir)
    fig_schedules(fig_dir, protocol["episodes"])
    ref_seed, best_cfg, best_seed = pick_runs(runs)
    fig_q(
        np.load(res_dir / "qtables" / f"REF_seed{ref_seed}.npy"),
        fig_dir / "fig12_q_politique_reference.png",
        f"référence, graine {ref_seed}",
    )
    q_best = np.load(res_dir / "qtables" / f"{best_cfg}_seed{best_seed}.npy")
    best_label = f"{LABELS.get(best_cfg, best_cfg)}, graine {best_seed}"
    fig_q(q_best, fig_dir / "fig13_q_politique_meilleure.png", best_label)
    gif_agent(fig_trajectory(q_best, fig_dir, best_label), fig_dir)
    fig_eval_curves(curves, fig_dir, protocol["eval_episodes"])
    fig_success(curves, fig_dir)
    fig_long(res_dir / "long", fig_dir)
    picked = {"reference_seed": ref_seed, "best_config": best_cfg, "best_seed": best_seed}
    (fig_dir / "figures.json").write_text(json.dumps(picked, indent=2), encoding="utf-8")
    print(f"Figures écrites dans {fig_dir} (meilleure exécution : {best_cfg}, graine {best_seed})")


if __name__ == "__main__":
    main()
