"""Génère les figures à partir de results/."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"
R = sys.argv[1] if len(sys.argv) > 1 else "results"
F = os.path.join(R, "figures"); os.makedirs(F, exist_ok=True)
C = np.load(f"{R}/curves.npz"); W = 100


def smooth(x):
    return np.convolve(x, np.ones(W) / W, mode="valid")


def group(names, labels, title, fname):
    plt.figure(figsize=(7, 4.2))
    for n, l in zip(names, labels):
        m = np.array([smooth(r) for r in C[n]]); mu, sd = m.mean(0), m.std(0)
        x = np.arange(W, W + len(mu))
        plt.plot(x, mu, label=l); plt.fill_between(x, mu - sd, mu + sd, alpha=0.15)
    plt.axhline(-110, color="k", ls="--", lw=1, label="seuil -110")
    plt.xlabel("Épisode"); plt.ylabel("Récompense cumulée (moy. glissante 100)")
    plt.title(title); plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{F}/{fname}", dpi=160); plt.close()


group(["E0_reference_QL"], ["Q-Learning (référence)"], "Courbe d'apprentissage – Q-Learning", "fig1_reference.png")
group(["E0_reference_QL", "E0_SARSA"], ["Q-Learning", "SARSA"], "Q-Learning vs SARSA", "fig2_qlearning_vs_sarsa.png")
group(["E1_alpha_0.008", "E1_alpha_0.05", "E0_reference_QL", "E1_alpha_0.2"], ["α=0,008", "α=0,05", "α=0,1", "α=0,2"], "Effet du taux d'apprentissage α", "fig3_alpha.png")
group(["E2_gamma_0.55", "E2_gamma_0.9", "E0_reference_QL"], ["γ=0,55", "γ=0,9", "γ=0,99"], "Effet du facteur d'actualisation γ", "fig4_gamma.png")
group(["E3_eps_decay_0.999", "E0_reference_QL", "E3_eps_decay_0.9999"], ["décroissance ε=0,999", "ε=0,9995", "ε=0,9999"], "Effet de la décroissance de ε", "fig5_epsilon.png")
group(["E4_bins_10", "E4_bins_12", "E0_reference_QL", "E4_bins_40"], ["N=10", "N=12", "N=20", "N=40"], "Effet de la granularité N", "fig6_bins.png")
Q = np.load(f"{R}/q_tables.npz")
k = [x for x in Q.files if x.startswith("E0_reference_QL")][0]
plt.figure(figsize=(5.5, 4.2))
plt.imshow(Q[k].argmax(-1).T, origin="lower", extent=[-1.2, 0.6, -0.07, 0.07], aspect="auto", cmap="viridis")
plt.colorbar(ticks=[0, 1, 2]).set_label("Action (0=gauche, 1=rien, 2=droite)")
plt.xlabel("Position"); plt.ylabel("Vitesse"); plt.title("Politique gloutonne apprise")
plt.tight_layout(); plt.savefig(f"{F}/fig7_policy.png", dpi=160); plt.close()
print("figures OK")
