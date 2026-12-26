"""Génère toutes les figures à partir de results/ (aucune donnée n'est simulée ici).

Usage : python src/plots.py [--results results]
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

from env_utils import POS_MAX, POS_MIN, VEL_MAX, VEL_MIN  # noqa: E402
from evaluate import run_greedy  # noqa: E402
from q_learning import log_decay  # noqa: E402

W = 100
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
ACTIONS = ["gauche (0)", "neutre (1)", "droite (2)"]


def smooth(x: np.ndarray) -> np.ndarray:
    """Moyenne glissante sur W épisodes."""
    return np.convolve(x, np.ones(W) / W, mode="valid")


def band(ax, curves: np.ndarray, label: str) -> None:
    """Trace moyenne ± écart-type entre graines des courbes lissées."""
    m = np.array([smooth(c) for c in curves])
    mu, sd = m.mean(0), m.std(0)
    x = np.arange(W, W + mu.size)
    ax.plot(x, mu, label=label, lw=1.4)
    ax.fill_between(x, mu - sd, mu + sd, alpha=0.18)


def finish(ax, fig, path: Path, title: str, ylabel: str = "Récompense cumulée (moy. glissante 100)",
           loc: str = "lower right", ncol: int = 1) -> None:
    ax.axhline(-110, color="k", ls="--", lw=1, label="seuil -110")
    ax.set_xlabel("Épisode"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=8, loc=loc, ncol=ncol); fig.tight_layout()
    fig.savefig(path, dpi=160); plt.close(fig)


def fig_reference(C, F: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    raw = C["REF__rewards"]
    ax.plot(np.arange(1, raw.shape[1] + 1), raw[0], color="0.6", lw=0.3, alpha=0.35, label="brute (graine 0)")
    band(ax, raw, "moy. glissante, moyenne ± é.-t. (5 graines)")
    ax.set_ylim(-205, -80)
    finish(ax, fig, F / "fig01_courbe_reference.png", "Q-learning, configuration de référence de l'article")


GROUPS = {
    "alpha": (["REF", "alpha_0.05", "alpha_0.1", "alpha_0.2"], ["α_min=0,008 (réf.)", "α_min=0,05", "α_min=0,1", "α_min=0,2"], "Effet du taux d'apprentissage α"),
    "gamma": (["REF", "gamma_0.9", "gamma_0.75", "gamma_0.55"], ["γ=0,99 (réf.)", "γ=0,9", "γ=0,75", "γ=0,55"], "Effet du facteur d'actualisation γ"),
    "decay": (["REF", "decay_50", "decay_25", "decay_10"], ["decay=100 (réf.)", "decay=50", "decay=25", "decay=10"], "Effet du paramètre de décroissance"),
    "epsilon": (["REF", "eps_0.05", "eps_0.1"], ["ε_min=0,01 (réf.)", "ε_min=0,05", "ε_min=0,1"], "Effet du taux d'exploration minimal ε"),
    "bins": (["N_8", "REF", "N_20", "N_40"], ["N=8", "N=12 (réf.)", "N=20", "N=40"], "Sensibilité à la discrétisation N×N"),
    "algo": (["REF", "SARSA"], ["Q-learning", "SARSA"], "Q-learning vs SARSA (même configuration)"),
}


def fig_groups(C, F: Path) -> None:
    for i, (g, (names, labels, title)) in enumerate(GROUPS.items(), start=2):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for n, lab in zip(names, labels):
            band(ax, C[f"{n}__rewards"], lab)
        ax.set_ylim(-205, -80)
        finish(ax, fig, F / f"fig{i:02d}_{g}.png", title)


def fig_bars(S: pd.DataFrame, rand: float, F: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(S))
    colors = ["tab:red" if c == "REF" else "tab:blue" for c in S["config"]]
    ax.bar(x, S["eval_mean"] + 200, bottom=-200, yerr=S["eval_mean_sd"], color=colors, capsize=3)
    ax.axhline(-110, color="k", ls="--", lw=1, label="seuil -110")
    ax.axhline(rand, color="tab:gray", ls=":", lw=1.2, label=f"aléatoire ({rand:.0f})")
    ax.set_xticks(x, S["config"], rotation=45, ha="right", fontsize=8)
    ax.set_ylim(-205, -90); ax.set_ylabel("Retour moyen glouton (100 épisodes)")
    ax.set_title("Évaluation gloutonne par configuration (moyenne ± é.-t. sur 5 graines)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(F / "fig08_evaluation_configs.png", dpi=160); plt.close(fig)


def fig_schedules(F: Path, episodes: int) -> None:
    t = np.arange(episodes)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for d in (100, 50, 25, 10):
        axes[0].plot(t, [log_decay(k, 0.01, d) for k in t], label=f"decay={d}")
        axes[1].plot(t, [log_decay(k, 0.008, d) for k in t], label=f"decay={d}")
    for ax, name in zip(axes, ("ε_t (ε_min=0,01)", "α_t (α_min=0,008)")):
        ax.set_xscale("log"); ax.set_xlabel("Épisode (échelle log)"); ax.set_title(name); ax.legend(fontsize=8)
    fig.suptitle("Décroissance : max(min, min(1, 1 − log10((t+1)/decay)))")
    fig.tight_layout(); fig.savefig(F / "fig09_decroissance_eps_alpha.png", dpi=160); plt.close(fig)


def fig_q(q: np.ndarray, F: Path, tag: str, label: str, num: int) -> None:
    ext = [POS_MIN, POS_MAX, VEL_MIN, VEL_MAX]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    visited = np.abs(q).sum(-1).T > 0
    v = np.where(visited, q.max(-1).T, np.nan)
    im = axes[0].imshow(v, origin="lower", extent=ext, aspect="auto", cmap="magma")
    fig.colorbar(im, ax=axes[0]).set_label("max_a Q(s,a)")
    axes[0].set_title(f"max_a Q(s,a) — {label}")
    pol = np.where(visited, q.argmax(-1).T, np.nan)
    cmap = matplotlib.colors.ListedColormap(["tab:blue", "lightgray", "tab:orange"])
    im2 = axes[1].imshow(pol, origin="lower", extent=ext, aspect="auto", cmap=cmap, vmin=-0.5, vmax=2.5)
    cb = fig.colorbar(im2, ax=axes[1], ticks=[0, 1, 2]); cb.ax.set_yticklabels(ACTIONS)
    axes[1].set_title(f"Politique gloutonne — {label}")
    for ax in axes:
        ax.set_xlabel("Position"); ax.set_ylabel("Vitesse"); ax.grid(False)
        ax.axvline(0.5, color="w" if ax is axes[0] else "k", ls="--", lw=0.8)
    fig.tight_layout(); fig.savefig(F / f"fig{num:02d}_q_politique_{tag}.png", dpi=160); plt.close(fig)


def fig_trajectory(q: np.ndarray, F: Path, label: str) -> list:
    traj = run_greedy(q, 1, record=True)["trajectory"]
    p, v, a = map(np.array, zip(*traj))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    sc = axes[0].scatter(p, v, c=a, cmap=matplotlib.colors.ListedColormap(["tab:blue", "lightgray", "tab:orange"]), s=10, vmin=-0.5, vmax=2.5)
    axes[0].plot(p, v, color="0.5", lw=0.6)
    axes[0].axvline(0.5, color="k", ls="--", lw=0.8)
    axes[0].set_xlabel("Position"); axes[0].set_ylabel("Vitesse"); axes[0].set_title("Trajectoire dans le plan de phase")
    cb = fig.colorbar(sc, ax=axes[0], ticks=[0, 1, 2]); cb.ax.set_yticklabels(ACTIONS)
    axes[1].plot(p, label="position"); axes[1].axhline(0.5, color="k", ls="--", lw=0.8, label="drapeau 0,5")
    axes[1].set_xlabel("Pas de temps"); axes[1].set_ylabel("Position"); axes[1].legend(fontsize=8)
    axes[1].set_title(f"Épisode glouton ({len(p)} pas) — {label}")
    fig.tight_layout(); fig.savefig(F / "fig12_trajectoire.png", dpi=160); plt.close(fig)
    return traj


def gif_agent(traj: list, F: Path) -> None:
    """Animation de l'épisode glouton (dessin matplotlib, pygame non requis)."""
    xs = np.linspace(POS_MIN, POS_MAX, 200)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(xs, np.sin(3 * xs), "k"); ax.plot([0.5, 0.5], [np.sin(1.5), np.sin(1.5) + 0.3], "r")
    car, = ax.plot([], [], "o", color="tab:blue", ms=10)
    txt = ax.text(-1.15, 1.05, "", fontsize=9); ax.set_ylim(-1.2, 1.3); ax.grid(False)
    ax.set_title("Agent glouton sur MountainCar-v0")
    def upd(k):
        x = traj[k][0]; car.set_data([x], [np.sin(3 * x)]); txt.set_text(f"pas {k}  action {traj[k][2]}")
        return car, txt
    FuncAnimation(fig, upd, frames=range(0, len(traj), 2), blit=True).save(F / "agent.gif", writer=PillowWriter(fps=20))
    plt.close(fig)


def fig_eval_curves(C, F: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for n, lab in (("REF", "Q-learning réf."), ("SARSA", "SARSA réf."), ("alpha_0.1", "α_min=0,1"), ("decay_10", "decay=10")):
        e = C[f"{n}__evals"]
        mu, sd = e[..., 1].mean(0), e[..., 1].std(0)
        ax.errorbar(e[0, :, 0], mu, yerr=sd, label=lab, capsize=2, marker="o", ms=3)
    finish(ax, fig, F / "fig13_evaluation_gloutonne_pendant_entrainement.png",
           "Retour glouton (20 épisodes) mesuré tous les 500 épisodes", "Retour moyen glouton",
           loc="upper left", ncol=3)
    ax.set_ylim(-205, -85)


def fig_success(C, F: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for n, lab in (("REF", "Q-learning réf."), ("SARSA", "SARSA"), ("alpha_0.1", "α_min=0,1"), ("N_40", "N=40")):
        m = np.array([smooth(s.astype(float)) for s in C[f"{n}__success"]])
        ax.plot(np.arange(W, W + m.shape[1]), m.mean(0), label=lab)
    ax.set_xlabel("Épisode"); ax.set_ylabel("Taux de réussite (moy. glissante 100)")
    ax.set_title("Taux d'atteinte du drapeau pendant l'entraînement"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(F / "fig14_taux_reussite.png", dpi=160); plt.close(fig)


def fig_long(R: Path, F: Path) -> None:
    """Expérience longue (results/long) : 30 000 épisodes."""
    L = R / "long" / "curves.npz"
    if not L.exists():
        return
    C = np.load(L)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for n, lab in (("REF", "Q-learning réf. (α_min=0,008)"), ("alpha_0.05", "Q-learning α_min=0,05"), ("SARSA", "SARSA réf.")):
        band(ax, C[f"{n}__rewards"], lab)
    ax.set_ylim(-205, -80)
    finish(ax, fig, F / "fig15_entrainement_long.png", "Entraînement long : 30 000 épisodes (5 graines)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Génère les figures.")
    ap.add_argument("--results", default="results")
    R = Path(ap.parse_args().results)
    F = R / "figures"; F.mkdir(parents=True, exist_ok=True)
    C = np.load(R / "curves.npz")
    S = pd.read_csv(R / "summary.csv")
    meta = json.loads((R / "meta.json").read_text(encoding="utf-8"))
    fig_reference(C, F); fig_groups(C, F)
    fig_bars(S, meta["random_baseline"]["mean"], F)
    fig_schedules(F, meta["episodes"])
    fig_q(np.load(R / "qtables" / "REF_seed0.npy"), F, "reference", "réf. N=12, graine 0", 10)
    best = S.sort_values("eval_mean", ascending=False).iloc[0]
    runs = pd.read_csv(R / "runs.csv")
    bseed = int(runs[runs.config == best.config].sort_values("eval_mean").iloc[-1].seed)
    qb = np.load(R / "qtables" / f"{best.config}_seed{bseed}.npy")
    fig_q(qb, F, "meilleure", f"{best.config}, graine {bseed}", 11)
    traj = fig_trajectory(qb, F, f"{best.config}, graine {bseed}")
    gif_agent(traj, F); fig_eval_curves(C, F); fig_success(C, F); fig_long(R, F)
    print(f"Figures écrites dans {F} (meilleure config : {best.config}, graine {bseed})")


if __name__ == "__main__":
    main()
