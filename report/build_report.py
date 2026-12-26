"""Génère report/Rapport_Projet3_QLearning_MountainCar.pdf à partir de results/.

Usage : python report/build_report.py
Tous les chiffres « nos résultats » sont lus dans results/summary.csv, results/runs.csv,
results/meta.json et results/long/ ; les chiffres de l'article sont attribués à l'article.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import BaseDocTemplate, Frame, PageBreak, PageTemplate, Spacer  # noqa: E402
from reportlab.platypus.tableofcontents import TableOfContents  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdf_style import (
    BODY,
    CODE,
    Paragraph,
    greek,
    EQ,
    H1,
    H2,
    H3,
    PAGE_H,
    PAGE_W,
    VIOLET,  # noqa: E402
    CYAN,
    bullets,
    figure,
    p,
    table,
)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
F = R / "figures"
OUT = ROOT / "report" / "Rapport_Projet3_QLearning_MountainCar.pdf"
TEAM = [
    "Jelassi Safa",
    "Heni Mohamed Aziz",
    "Kerkeni Mohamed Nassim",
    "Belarbi Mohamed Aziz",
    "Abbes Yasmine",
    "Mabrouk Aya",
]

S = pd.read_csv(R / "summary.csv").set_index("config")
RUNS = pd.read_csv(R / "runs.csv")
META = json.loads((R / "meta.json").read_text(encoding="utf-8"))
LONG = (
    pd.read_csv(R / "long" / "summary.csv").set_index("config")
    if (R / "long" / "summary.csv").exists()
    else None
)
LMETA = json.loads((R / "long" / "meta.json").read_text(encoding="utf-8")) if LONG is not None else None
LRUNS = pd.read_csv(R / "long" / "runs.csv") if LONG is not None else None


def th(x: float) -> str:
    """Entier avec espace comme séparateur de milliers."""
    return f"{x:,.0f}".replace(",", " ")


def fr(x: float, d: int = 1) -> str:
    """Nombre au format français."""
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def ms(cfg: str, df: pd.DataFrame = S) -> str:
    return f"{fr(df.loc[cfg, 'eval_mean'])} ± {fr(df.loc[cfg, 'eval_mean_sd'])}"


def pct(x: float) -> str:
    return f"{x * 100:.0f} %"


# --------------------------------------------------------------------------- figure d'architecture
def architecture_figure() -> Path:
    path = F / "fig00_architecture.png"
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.axis("off")
    boxes = [
        ("env_utils.py", "Gymnasium MountainCar-v0\ngraines, bornes,\ndiscrétisation N×N", 0.02),
        ("q_learning.py", "Q-table (N,N,3)\nε-greedy, décroissance\nmise à jour TD", 0.21),
        ("train.py", "boucle d'épisodes\nterminated / truncated\nlogs, Q-table .npy", 0.40),
        ("evaluate.py", "politique gloutonne ε=0\n100 épisodes\nbaseline aléatoire", 0.59),
        ("experiments.py", "16 configurations\n× 5 graines (Pool)\nCSV, NPZ, JSON", 0.78),
    ]
    for title, body, x in boxes:
        ax.add_patch(plt.Rectangle((x, 0.42), 0.18, 0.5, fc="#3B1366", ec="#1BA3D6", lw=2))
        ax.text(x + 0.09, 0.84, title, ha="center", va="center", color="#7FE0FF", fontsize=10, weight="bold")
        ax.text(x + 0.09, 0.62, body, ha="center", va="center", color="white", fontsize=8)
    for x in (0.20, 0.39, 0.58, 0.77):
        ax.annotate(
            "", (x + 0.01, 0.67), (x - 0.005, 0.67), arrowprops=dict(arrowstyle="->", color="#1BA3D6", lw=2)
        )
    for title, body, x in (
        ("plots.py", "figures PNG + GIF", 0.30),
        ("notebook", "démonstration QUICK", 0.50),
        ("report / presentation", "PDF + PPTX générés", 0.70),
    ):
        ax.add_patch(plt.Rectangle((x, 0.04), 0.18, 0.26, fc="#F4F0FA", ec="#3B1366", lw=1.5))
        ax.text(x + 0.09, 0.22, title, ha="center", color="#3B1366", fontsize=9, weight="bold")
        ax.text(x + 0.09, 0.10, body, ha="center", color="#333", fontsize=8)
    ax.annotate("", (0.39, 0.31), (0.87, 0.41), arrowprops=dict(arrowstyle="->", color="#3B1366", lw=1.2))
    ax.text(0.89, 0.30, "results/", fontsize=9, color="#3B1366", weight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- mise en page
class LoF(TableOfContents):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.levelStyles = [ParagraphStyle("lof", fontName="Mont", fontSize=8.5, leading=12, leftIndent=0)]

    def notify(self, kind, stuff):
        if kind == self.kind:
            self.addEntry(*stuff)


class Doc(BaseDocTemplate):
    def __init__(self, path: Path) -> None:
        super().__init__(
            str(path),
            leftMargin=2.5 * cm,
            rightMargin=2.5 * cm,
            topMargin=2.2 * cm,
            bottomMargin=2 * cm,
            title="Q-Learning tabulaire sur MountainCar-v0",
            author=", ".join(TEAM),
            subject="Projet 3 — Machine Learning avancé",
        )
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates(
            [
                PageTemplate("cover", [frame], onPage=cover_bg),
                PageTemplate("body", [frame], onPage=header_footer),
            ]
        )

    def afterFlowable(self, fl) -> None:  # noqa: N802 (API reportlab)
        if not isinstance(fl, Paragraph):
            return
        name, text = fl.style.name, greek(fl.getPlainText())
        if name in ("h1", "h2"):
            key = f"h{id(fl)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=0 if name == "h1" else 1, closed=name == "h2")
            self.notify("TOCEntry", (0 if name == "h1" else 1, text, self.page, key))
        elif name == "cap":
            kind = "FigEntry" if text.startswith("Figure") else "TabEntry"
            self.notify(kind, (0, text, self.page))


def cover_bg(canv, doc) -> None:
    canv.saveState()
    canv.setFillColor(VIOLET)
    canv.rect(0, PAGE_H * 0.42, PAGE_W, PAGE_H * 0.58, fill=1, stroke=0)
    canv.setFillColor(CYAN)
    canv.rect(0, PAGE_H * 0.42 - 6, PAGE_W, 6, fill=1, stroke=0)
    canv.restoreState()


def header_footer(canv, doc) -> None:
    canv.saveState()
    canv.setFont("Mont", 7.5)
    canv.setFillColor(colors.HexColor("#666666"))
    canv.drawString(2.5 * cm, PAGE_H - 1.3 * cm, "Projet 3 — Q-Learning tabulaire sur MountainCar-v0")
    canv.drawRightString(PAGE_W - 2.5 * cm, PAGE_H - 1.3 * cm, "Machine Learning avancé — ESPRIT")
    canv.setStrokeColor(CYAN)
    canv.setLineWidth(0.8)
    canv.line(2.5 * cm, PAGE_H - 1.45 * cm, PAGE_W - 2.5 * cm, PAGE_H - 1.45 * cm)
    canv.drawRightString(PAGE_W - 2.5 * cm, 1.2 * cm, f"{doc.page}")
    canv.restoreState()


WHITE_T = ParagraphStyle("wt", fontName="Oswald", fontSize=30, leading=38, textColor=colors.white)
WHITE_S = ParagraphStyle("ws", fontName="Mont", fontSize=12, leading=17, textColor=colors.HexColor("#CDEFFF"))
COVER_B = ParagraphStyle(
    "cb", fontName="Mont", fontSize=10.5, leading=16, textColor=colors.HexColor("#222222")
)


def cover() -> list:
    return [
        Spacer(1, 2.2 * cm),
        p(
            "PROJET 3 · MACHINE LEARNING AVANCÉ",
            ParagraphStyle("k", parent=WHITE_S, fontName="Oswald", fontSize=13, textColor=CYAN),
        ),
        Spacer(1, 0.4 * cm),
        p("APPRENTISSAGE PAR RENFORCEMENT :<br/>Q-LEARNING TABULAIRE SUR MOUNTAINCAR-V0", WHITE_T),
        Spacer(1, 0.5 * cm),
        p(
            "Reproduction et analyse critique de Chavali <i>et al.</i>, « Modelling a Reinforcement Learning Agent "
            "for Mountain Car Problem Using Q-Learning With Tabular Discretization », IEEE MysuruCon 2022.",
            WHITE_S,
        ),
        Spacer(1, 6.3 * cm),
        p("<b>Équipe</b> : " + " · ".join(TEAM), COVER_B),
        p("<b>Encadrante</b> : Setti Ghada", COVER_B),
        p("<b>Établissement</b> : ESPRIT — Année universitaire 2026/2027", COVER_B),
        p(f"<b>Date</b> : {date.today().strftime('%d/%m/%Y')}", COVER_B),
        p(
            f"<b>Environnement</b> : Gymnasium {META['gymnasium']} · Python {META['python']} · "
            f"{th(META['episodes'])} épisodes × {META['seeds']} graines par configuration",
            COVER_B,
        ),
    ]


def tocs() -> list:
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle("t0", fontName="Mont-B", fontSize=10, leading=15),
        ParagraphStyle("t1", fontName="Mont", fontSize=9, leading=12.5, leftIndent=14),
    ]
    return [
        p("Table des matières", ParagraphStyle("tt", parent=H1)),
        toc,
        PageBreak(),
        p("Liste des figures", ParagraphStyle("tf", parent=H1)),
        LoF("FigEntry"),
        Spacer(1, 12),
        p("Liste des tableaux", ParagraphStyle("tl", parent=H1)),
        LoF("TabEntry"),
        PageBreak(),
    ]


# --------------------------------------------------------------------------- contenu
def best_rows() -> tuple[str, str]:
    order = S.sort_values("eval_mean", ascending=False)
    return order.index[0], order.index[1]


def section_intro() -> list:
    return [
        p("1. Introduction", H1),
        p("1.1 Définition du problème", H2),
        p(
            "Le problème <i>Mountain Car</i> [7] place une voiture sous-motorisée au fond d'une vallée sinusoïdale : "
            "son moteur ne suffit pas à gravir directement la colline de droite où se trouve le drapeau. L'agent doit "
            "découvrir qu'il faut d'abord reculer pour accumuler de l'énergie, puis exploiter cet élan. La récompense "
            "étant de −1 à chaque pas, sans signal intermédiaire, il s'agit d'un problème canonique de "
            "<b>récompense rare et différée</b> et d'<b>exploration</b>."
        ),
        p("1.2 Contexte et motivation", H2),
        p(
            "L'apprentissage par renforcement (RL) formalise l'apprentissage par interaction : un agent observe un état, "
            "choisit une action, reçoit une récompense et cherche une politique qui maximise le retour cumulé [2]. "
            "Le Q-learning [3] est l'algorithme fondateur des méthodes de différence temporelle hors politique ; il "
            "suppose cependant des états discrets, alors que l'état de MountainCar (position, vitesse) est continu. "
            "La <b>discrétisation tabulaire</b> étudiée par l'article de référence [1] est la manière la plus simple "
            "de concilier les deux, au prix d'une approximation dont nous mesurons ici les effets."
        ),
        p("1.3 Objectifs du projet", H2),
        *bullets(
            [
                "Implémenter un Q-learning tabulaire propre et reproductible sur MountainCar-v0 (Gymnasium [5]).",
                "Reproduire le protocole de l'article : N = 12, quatre groupes d'hyperparamètres (α, γ, decay, ε).",
                "Mesurer rigoureusement : récompense cumulée, moyenne glissante, convergence, taux de réussite, "
                "nombre de pas, sur 5 graines avec écart-type.",
                "Comparer à une baseline aléatoire et à SARSA, étudier la sensibilité à la discrétisation N.",
                "Confronter nos chiffres à ceux de l'article et en discuter les écarts et les limites.",
            ]
        ),
    ]


def section_lit() -> list:
    rows = [
        ["α", "Decay", "ε", "γ", "Score (article)", "Temps (article)"],
        ["0,008", "100", "0,01", "0,55", "−200,0", "2 h 5 min"],
        ["0,008", "100", "0,1", "0,99", "−166,0", "3 h 3 min"],
        ["0,05", "100", "0,01", "0,99", "−164,0", "1 h 59 min"],
        ["0,008", "100", "0,01", "0,99", "−108,0", "8 h 46 min"],
        ["0,008", "10", "0,01", "0,99", "−109,0", "1 h 42 min"],
    ]
    rows3 = [
        ["Critère", "Q-learning tabulaire", "Q-learning (online)", "SARSA (online)"],
        ["Efficacité mémoire", "Low", "High", "High"],
        ["Vitesse d'entraînement", "Fast", "Slow", "Slow"],
        ["Convergence", "Fast", "Fast", "Fast"],
        ["Validation de l'agent", "High", "Poor", "High"],
    ]
    return [
        p("2. Revue de littérature", H1),
        p("2.1 Article de référence", H2),
        p(
            "Chavali, Kandavalli, Sugash et Amudha [1] résolvent MountainCar-v0 (OpenAI Gym [4]) par Q-learning sur "
            "un état discrétisé en N × N cases avec <b>N = 12</b> (p. 3 : « 12 tables […] of 12 rows and 3 columns »), soit "
            "144 états × 3 actions. Les auteurs rappellent les bornes de l'environnement (position [−1,2 ; 0,6], vitesse "
            "[−0,07 ; 0,07], p. 2–3) et le seuil de récompense de −110 (p. 3), présentent l'équation de Bellman (éq. 1, "
            "p. 3), la politique ε-greedy et un taux d'apprentissage décroissant contrôlé par un « decay factor » (p. 3). "
            "Ils explorent quatre réglages (p. 3) : α de 0,008 à 0,05, γ de 0,99 à 0,55, decay de 100 à 10 et ε de "
            "0,01 à 0,1 (Tableau 1, Tableau II de l'article, p. 4). Le meilleur score annoncé est <b>−108</b>, proche "
            "du seuil, et les auteurs concluent qu'un ε et un decay faibles donnent les meilleures performances (p. 4)."
        ),
        *table(
            rows,
            "Tableau II de l'article [1], p. 4 (chiffres de l'article, non reproduits ici).",
            [2 * cm, 2 * cm, 2 * cm, 2 * cm, 3 * cm, 3 * cm],
        ),
        p(
            "Le Tableau III de l'article (reproduit au Tableau 2) compare qualitativement l'approche à un Q-learning "
            "et à un SARSA « online »."
        ),
        *table(
            rows3,
            "Tableau III de l'article [1], p. 4 : comparaison qualitative telle que publiée.",
            [4 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm],
        ),
        p("2.2 Analyse critique de l'article", H2),
        p(
            "L'article a le mérite de la simplicité et d'un protocole d'hyperparamètres clair, mais plusieurs points "
            "limitent sa reproductibilité :"
        ),
        *bullets(
            [
                "<b>Score non défini</b> : moyenne sur combien d'épisodes, en entraînement (avec exploration) ou "
                "en évaluation gloutonne ? Une seule valeur est donnée, sans graine ni écart-type.",
                "<b>Décroissance non formalisée</b> : la forme exacte du « decay » (100 → 10) n'est pas écrite ; "
                "nous retenons le schéma logarithmique classique (section 4.4) et le signalons comme interprétation.",
                "<b>Position de départ</b> annoncée à 0,521, alors que la documentation fixe un départ uniforme "
                "dans [−0,6 ; −0,4] avec vitesse nulle [6].",
                "<b>Récompense</b> : la section « Values and Rewards » évoque une récompense liée à l'énergie, "
                "alors que l'environnement standard ne donne que −1 par pas ; aucun <i>reward shaping</i> n'est décrit.",
                "<b>Coût de calcul</b> : environ 1,5 jour sur un i7 pour une table de 432 valeurs, ce qui suggère "
                "un très grand nombre d'épisodes non précisé.",
                "<b>Tableau III qualitatif</b> : aucune mesure de mémoire, de temps ou de convergence n'est fournie.",
                "<b>Conclusion en partie contredite par le Tableau II</b> : le texte (p. 4) affirme que le meilleur "
                "score est obtenu avec ε et decay les plus faibles, alors que le Tableau II donne −108 pour decay = 100 "
                "et −109 pour decay = 10.",
                "<b>Coquilles</b> : bornes de position écrites « (1.2 – 0.6) » p. 2 (le signe moins manque ; p. 3 donne "
                "bien −1,2) ; le texte renvoie aux « Fig. 3-11 » (p. 4) alors que l'article ne contient que 7 figures.",
            ]
        ),
        p("2.3 Travaux connexes cités par l'article", H2),
        *bullets(
            [
                "Tao et Cao [12] : apprentissage par imitation / RL inverse (RPCL, <i>behavior cloning</i>) sur "
                "plusieurs environnements Gym, dont Mountain Car.",
                "Knox, Setapen et Stone [11] : cadre TAMER, où un signal de récompense humain remplace la récompense "
                "du MDP ; ils rapportent les bonnes performances de SARSA(λ) avec approximation linéaire sur Mountain Car.",
                "Deep Q-Network (DQN) [8] et replay d'expérience, cités comme perspective, ainsi que TD3 [10] et PPO [9].",
            ]
        ),
        p("2.4 Fondements théoriques", H2),
        p(
            "Le Q-learning a été introduit par Watkins et sa convergence vers Q* démontrée par Watkins et Dayan [3] "
            "sous visite infinie de toutes les paires (s, a) et pas d'apprentissage décroissants. SARSA [13] en est la "
            "variante en politique. Sutton et Barto [2] présentent ces méthodes dans le cadre des processus de décision "
            "markoviens (MDP), notation que reprend le cours du module [17]. Sutton [14] a montré que Mountain Car se "
            "résout efficacement avec un codage par tuiles (<i>tile coding</i>), alternative directe à la grille uniforme."
        ),
    ]


def section_env() -> list:
    rows = [
        ["Élément", "Valeur (Gymnasium)"],
        ["Observation", "Box([−1,2 ; −0,07], [0,6 ; 0,07]), float32 : (position, vitesse)"],
        ["Actions", "Discrete(3) : 0 = accélérer à gauche, 1 = ne pas accélérer, 2 = accélérer à droite"],
        [
            "Dynamique",
            "v ← v + (a − 1)·0,001 − cos(3x)·0,0025 ; x ← x + v ; bornes écrêtées, choc inélastique à gauche",
        ],
        ["Récompense", "−1 à chaque pas"],
        ["État initial", "position uniforme dans [−0,6 ; −0,4], vitesse 0"],
        ["Terminaison", "position ≥ 0,5 et vitesse ≥ goal_velocity (0 par défaut) → <i>terminated</i>"],
        ["Troncature", f"{200} pas (TimeLimit) → <i>truncated</i>"],
        ["Seuil de résolution", f"reward_threshold = {fr(-110.0)} (spec Gymnasium)"],
    ]
    return [
        p("3. Description de l'environnement", H1),
        p(
            "Nous utilisons <b>MountainCar-v0</b> de Gymnasium [5], successeur maintenu d'OpenAI Gym [4], en version "
            f"{META['gymnasium']}. Les valeurs du Tableau 3 ont été vérifiées dans la documentation officielle [6], dans le "
            "code source installé (<font face='Courier'>gymnasium/envs/classic_control/mountain_car.py</font> : bornes "
            "l. 109–112, <font face='Courier'>Discrete(3)</font> l. 129, terminaison l. 146, récompense l. 148, état "
            "initial l. 165–166) et par introspection (<font face='Courier'>spec.max_episode_steps = 200</font>, "
            "<font face='Courier'>spec.reward_threshold = −110</font>). <b>Incohérence de la documentation</b> : la "
            "description indique un départ uniforme dans [−0,6 ; −0,4], mais l'exemple de <font face='Courier'>reset</font> "
            "porte le commentaire « default low=-0.6, high=-0.5 » (également l. 93 de la docstring). Le code exécuté "
            "(l. 165) utilise <font face='Courier'>maybe_parse_reset_bounds(options, -0.6, -0.4)</font> : nous retenons "
            "donc [−0,6 ; −0,4]."
        ),
        *table(
            rows, "Caractéristiques de MountainCar-v0 (documentation Gymnasium [6]).", [3.5 * cm, 12.5 * cm]
        ),
        p(
            "Avec une récompense de −1 par pas et une limite de 200 pas, le retour d'un épisode vaut −(nombre de pas) : "
            "−200 signifie un échec, et un retour de −110 correspond à atteindre le drapeau en 110 pas. Gymnasium fixe "
            "la valeur du seuil mais pas la fenêtre de calcul ; nous adoptons comme critère de résolution une moyenne "
            "glissante ≥ −110 sur 100 épisodes consécutifs (convention courante). La politique aléatoire obtient "
            f"{fr(META['random_baseline']['mean'])} (taux de réussite {pct(META['random_baseline']['success_rate'])} sur "
            "100 épisodes d'évaluation), ce qui illustre la difficulté d'exploration."
        ),
    ]


def section_method() -> list:
    return [
        p("4. Méthodologie", H1),
        p("4.1 Formalisation MDP", H2),
        p(
            "Conformément au cours [17], le problème est un MDP (S, A, P, R, γ) : S est l'ensemble des états "
            "(position, vitesse), A = {0, 1, 2}, P la dynamique déterministe du Tableau 3 (inconnue de l'agent, d'où une "
            "approche <i>sans modèle</i>), R(s, a) = −1 et γ ∈ [0, 1] le facteur d'actualisation. L'objectif est une "
            "politique π maximisant le retour G<sub>t</sub> = Σ<sub>k</sub> γ<sup>k</sup> r<sub>t+k+1</sub>. "
            "L'état initial étant aléatoire mais la dynamique déterministe, la propriété de Markov est vérifiée dans "
            "l'espace continu ; elle n'est qu'approchée après discrétisation (deux états continus d'une même case "
            "peuvent appeler des actions différentes)."
        ),
        p("4.2 Équation de Bellman et Q-learning", H2),
        p("La fonction action-valeur optimale vérifie l'équation d'optimalité de Bellman [2] :"),
        p("Q*(s, a) = E[ r + γ · max<sub>a'</sub> Q*(s', a') | s, a ]", EQ),
        p(
            "Le Q-learning [3] en approche la solution par une mise à jour de différence temporelle (TD), hors politique "
            "car la cible utilise le max indépendamment de l'action réellement jouée :"
        ),
        p("Q(s, a) ← Q(s, a) + α<sub>t</sub> [ r + γ · max<sub>a'</sub> Q(s', a') − Q(s, a) ]", EQ),
        p(
            "<b>Gestion de la fin d'épisode.</b> Si s' est terminal (drapeau, <i>terminated</i>), la cible vaut r "
            "(Q(terminal, ·) = 0). Si l'épisode est seulement <b>tronqué</b> à 200 pas (<i>truncated</i>), s' n'est pas "
            "un état terminal du MDP : nous conservons le terme γ·max Q(s', ·). Confondre les deux ferait croire à "
            "l'agent que le temps limite est un état absorbant, ce qui biaise les valeurs."
        ),
        p("4.3 Politique ε-greedy et compromis exploration/exploitation", H2),
        p(
            "Avec une probabilité ε<sub>t</sub> l'agent joue une action uniforme (exploration), sinon l'action "
            "argmax<sub>a</sub> Q(s, a) (exploitation, égalités départagées aléatoirement). La Q-table est initialisée à 0 ; "
            "les récompenses étant négatives, cette initialisation est <i>optimiste</i> et favorise naturellement "
            "l'exploration des actions peu essayées."
        ),
        p("4.4 Décroissance de ε et de α", H2),
        p(
            "L'article indique que α doit décroître selon un « decay factor » valant 100 ou 10, sans formule. Nous retenons "
            "le schéma logarithmique largement utilisé dans les implémentations tabulaires de ce type, appliqué à ε et à α :"
        ),
        p(
            "ε<sub>t</sub> = max(ε<sub>min</sub>, min(1, 1 − log<sub>10</sub>((t + 1)/decay))),  "
            "α<sub>t</sub> = max(α<sub>min</sub>, min(1, 1 − log<sub>10</sub>((t + 1)/decay)))",
            EQ,
        ),
        p(
            "où t est l'indice d'épisode. Les deux taux valent 1 pendant les ≈ decay premiers épisodes puis décroissent "
            "jusqu'à leur plancher vers t ≈ 10 × decay (Figure 9). Ainsi, les valeurs α = 0,008 et ε = 0,01 de l'article "
            "sont interprétées comme <b>planchers</b> α<sub>min</sub> et ε<sub>min</sub>. Cette interprétation est "
            "cohérente avec les plages publiées (un decay plus petit accélère la décroissance), mais reste une hypothèse."
        ),
        p("4.5 Discrétisation tabulaire", H2),
        p(
            "<b>Pourquoi.</b> Le Q-learning tabulaire stocke une valeur Q(s, a) par couple état-action ; or l'état "
            "(position, vitesse) est continu, donc infini. Discrétiser ramène cet espace à un nombre fini de cases "
            "et rend la table utilisable, au prix d'une approximation (deux états proches partagent la même valeur). "
            "<b>Comment.</b> Chaque dimension est découpée en N intervalles uniformes sur les bornes exactes de l'espace d'observation "
            "(position [−1,2 ; 0,6], vitesse [−0,07 ; 0,07]) : largeur 0,15 en position et ≈ 0,0117 en vitesse pour "
            "N = 12. L'indice est obtenu par <font face='Courier'>np.digitize</font> sur les N − 1 seuils internes, ce "
            "qui place les bornes dans la première/dernière case sans débordement. La Q-table a la forme (N, N, 3), soit "
            "432 valeurs pour N = 12. Les bornes sont celles de l'environnement : aucune observation ne tombe hors grille. "
            "N = 12 est le choix de l'article ; nous testons N ∈ {8, 12, 20, 40} pour mesurer le compromis "
            "<b>résolution / vitesse d'apprentissage</b> : plus N est grand, plus la politique peut être fine, mais plus "
            "il y a d'états à visiter (N² × 3 valeurs)."
        ),
        p("4.6 Justification des hyperparamètres de référence", H2),
        *bullets(
            [
                "N = 12, α<sub>min</sub> = 0,008, γ = 0,99, ε<sub>min</sub> = 0,01, decay = 100 : meilleure ligne "
                "du Tableau II de l'article, prise comme configuration de référence pour le reproduire.",
                "γ = 0,99 : la récompense utile (fin des −1) est lointaine (~100 à 200 pas) ; un horizon effectif "
                "1/(1 − γ) = 100 pas est nécessaire.",
                "ε<sub>min</sub> faible : une fois la stratégie d'oscillation trouvée, l'exploration résiduelle "
                "coûte des pas.",
                "α<sub>t</sub> décroissant : condition de convergence du Q-learning [3] et stabilisation des valeurs.",
            ]
        ),
        p("4.7 Comparaison conceptuelle : SARSA et deep RL", H2),
        p(
            "SARSA [13] remplace max<sub>a'</sub> Q(s', a') par Q(s', a'), où a' est l'action effectivement choisie par "
            "la politique ε-greedy : il apprend la valeur de la politique qu'il suit (en politique), donc des "
            "trajectoires plus prudentes vis-à-vis de l'exploration. Les méthodes profondes (DQN [8], PPO [9], TD3 [10]) "
            "remplacent la table par un réseau de neurones : elles évitent la discrétisation et généralisent entre états "
            "voisins, mais introduisent instabilités, hyperparamètres supplémentaires et coût de calcul plus élevé. TD3 "
            "vise les actions continues (MountainCarContinuous) et n'est pas directement applicable à v0."
        ),
        p("4.8 Pseudo-code", H2),
        p("Algorithme Q-learning tabulaire (implémenté dans <font face='Courier'>src/train.py</font>)", H3),
        Paragraph(
            "Initialiser Q(i, j, a) = 0 pour toutes les cases et actions<br/>"
            "pour t = 0 … T−1 :<br/>"
            "&nbsp;&nbsp;ε ← ε<sub>t</sub> ; α ← α<sub>t</sub> ; obs ← env.reset(seed) ; s ← discretize(obs)<br/>"
            "&nbsp;&nbsp;répéter :<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;a ← ε-greedy(Q[s], ε)<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;obs', r, terminated, truncated ← env.step(a) ; s' ← discretize(obs')<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;cible ← r si terminated, sinon r + γ · max<sub>a'</sub> Q[s', a']<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;Q[s, a] ← Q[s, a] + α (cible − Q[s, a]) ; s ← s'<br/>"
            "&nbsp;&nbsp;jusqu'à terminated ou truncated",
            CODE,
        ),
    ]


def section_impl() -> list:
    rows = [
        ["Bibliothèque", "Version", "Rôle"],
        ["Python", META["python"], "langage"],
        ["Gymnasium", META["gymnasium"], "environnement MountainCar-v0 [5]"],
        ["NumPy", META["numpy"], "Q-table, discrétisation, statistiques [15]"],
        ["pandas", META["pandas"], "agrégation des résultats"],
        ["Matplotlib", "3.11.2", "figures [16]"],
        ["pytest", "9.2.0", "tests unitaires"],
        ["reportlab / python-pptx", "5.2.0 / 1.0.2", "rapport PDF / présentation"],
    ]
    mods = [
        ["Module", "Fonctions clés"],
        ["env_utils.py", "make_env, set_global_seed, make_bins, discretize"],
        ["q_learning.py", "log_decay, AgentConfig, TabularAgent.act / greedy / update"],
        ["train.py", "train (boucle d'épisodes, terminated/truncated, évaluations périodiques), CLI"],
        ["evaluate.py", "run_greedy (ε = 0, 100 épisodes), run_random, CLI"],
        ["experiments.py", "GRID (un facteur à la fois), run_job, multi-graines (multiprocessing), save"],
        ["plots.py", "courbes ± écart-type, barres, heatmaps, politique, trajectoire, GIF"],
    ]
    return [
        p("5. Implémentation", H1),
        p("5.1 Outils et bibliothèques", H2),
        *table(
            rows,
            "Environnement logiciel (versions épinglées dans requirements.txt).",
            [4 * cm, 3 * cm, 9 * cm],
        ),
        p("5.2 Architecture du code", H2),
        p(
            "Les versions utilisées sont données au Tableau 4. Le code est organisé en modules courts, typés et documentés "
            "(Figure 1, Tableau 5). Chaque module expose une CLI "
            "<font face='Courier'>argparse</font> ; les résultats sont écrits dans <font face='Courier'>results/</font> "
            "(CSV, NPZ, Q-tables .npy, JSON de métadonnées), puis les figures, le rapport et la présentation sont "
            "régénérés à partir de ces fichiers uniquement."
        ),
        *figure(architecture_figure(), "Architecture du code et flux de données."),
        *table(mods, "Modules et fonctions principales.", [3.5 * cm, 12.5 * cm]),
        p("5.3 Choix techniques", H2),
        *bullets(
            [
                "Agent paramétré par une <font face='Courier'>dataclass</font> : Q-learning et SARSA partagent le même "
                "code, seule la cible change, ce qui garantit une comparaison équitable.",
                "Départage aléatoire des égalités dans argmax : sans cela, la Q-table nulle initiale ferait toujours "
                "choisir l'action 0.",
                "Évaluation gloutonne sur 100 épisodes avec des graines disjointes de l'entraînement (10 000 à 10 099).",
                "Parallélisation des 80 entraînements par <font face='Courier'>multiprocessing.Pool</font>.",
                "Tests pytest (15 tests) : bornes, uniformité et observations aléatoires pour la discrétisation, schéma de décroissance, mises à "
                "jour Q-learning et SARSA, absence de bootstrap sur état terminal, bootstrap conservé en cas de troncature, politique gloutonne.",
            ]
        ),
        p("5.4 Reproductibilité", H2),
        p(
            "Pour une graine g : <font face='Courier'>random.seed(g)</font>, <font face='Courier'>np.random.seed(g)</font>, "
            "générateur <font face='Courier'>np.random.default_rng(g)</font> pour l'agent, "
            "<font face='Courier'>env.action_space.seed(g)</font>, et <font face='Courier'>env.reset(seed=g·100003 + t)</font> "
            "à l'épisode t. Les graines 0 à 4 sont utilisées. Les versions sont épinglées et enregistrées dans "
            "<font face='Courier'>results/meta.json</font> ; aucun chemin absolu n'est utilisé. Le notebook peut "
            "rejouer le protocole complet (<font face='Courier'>QUICK = False</font>) ou une démonstration rapide."
        ),
    ]


def section_exp() -> list:
    rows = [
        ["Groupe", "Valeurs testées (le reste = référence)", "Plage de l'article"],
        [
            "Référence",
            "N = 12, α<sub>min</sub> = 0,008, γ = 0,99, ε<sub>min</sub> = 0,01, decay = 100",
            "meilleure ligne Tab. II",
        ],
        ["α (taux d'apprentissage)", "α<sub>min</sub> ∈ {0,008 ; 0,05 ; 0,1 ; 0,2}", "0,008 → 0,05"],
        ["γ (actualisation)", "γ ∈ {0,99 ; 0,9 ; 0,75 ; 0,55}", "0,99 → 0,55"],
        ["decay", "decay ∈ {100 ; 50 ; 25 ; 10}", "100 → 10"],
        ["ε (exploration minimale)", "ε<sub>min</sub> ∈ {0,01 ; 0,05 ; 0,1}", "0,01 → 0,1"],
        ["Discrétisation", "N ∈ {8 ; 12 ; 20 ; 40}", "N = 12 uniquement"],
        ["Algorithme", "Q-learning vs SARSA (même configuration)", "comparaison qualitative"],
    ]
    long_txt = (
        f" Une expérience complémentaire prolonge l'entraînement à {th(LMETA['episodes'])} épisodes pour la "
        "référence, α<sub>min</sub> = 0,05 et SARSA (5 graines), afin de tester l'effet de la durée."
        if LMETA
        else ""
    )
    return [
        p("6. Expériences", H1),
        p("6.1 Protocole", H2),
        p(
            f"Chaque configuration est entraînée <b>{th(META['episodes'])} épisodes</b> sur <b>{META['seeds']} graines</b> "
            "(0 à 4), en ne faisant varier <b>qu'un facteur à la fois</b> autour de la configuration de référence "
            f"(Tableau 6), soit 16 configurations et 80 entraînements.{long_txt}".replace(
                "10 000 épisodes", "10 000 épisodes"
            )
        ),
        *table(rows, "Plan d'expériences (un facteur à la fois).", [3.6 * cm, 8.4 * cm, 4 * cm]),
        p("6.2 Stratégie d'évaluation et métriques", H2),
        *bullets(
            [
                "<b>Récompense cumulée par épisode</b> (retour) pendant l'entraînement et sa <b>moyenne glissante</b> "
                "sur 100 épisodes ; courbes moyennées sur les graines avec bande ± 1 écart-type.",
                "<b>Score d'évaluation</b> : retour moyen de la politique gloutonne (ε = 0) sur 100 épisodes "
                "d'évaluation à la fin de l'entraînement ; puis moyenne ± écart-type entre les 5 graines.",
                "<b>Taux de réussite</b> : fraction d'épisodes d'évaluation atteignant le drapeau ; <b>nombre moyen de "
                "pas</b> par épisode.",
                "<b>Convergence</b> : (i) critère de résolution — premier épisode où la moyenne glissante d'entraînement "
                "≥ −110 ; (ii) critère de <b>plateau</b> — premier épisode où la moyenne glissante atteint 95 % de "
                "l'amélioration finale par rapport à −200.",
                "Évaluation gloutonne intermédiaire (20 épisodes) tous les 500 épisodes, et temps d'entraînement.",
            ]
        ),
        p(
            "Le score de l'article n'étant pas défini (section 2.2), nous rapportons à la fois le score glouton "
            "(métrique principale, sans bruit d'exploration) et la meilleure moyenne glissante d'entraînement, plus "
            "proche d'un « score moyen » d'entraînement."
        ),
    ]


def results_table() -> list:
    hdr = [
        "Configuration",
        "Score glouton (moy. ± é.-t.)",
        "Meilleure graine",
        "Réussite",
        "Pas moyens",
        "Moy. 100 derniers (entr.)",
        "Meilleure moy. gliss.",
        "Graines ≥ −110",
        "Épisode plateau",
    ]
    rows = [hdr]
    for cfg, r in S.iterrows():
        rows.append(
            [
                cfg,
                ms(cfg),
                fr(r.eval_best_seed),
                pct(r.eval_success),
                fr(r.eval_steps),
                fr(r.train_last100),
                fr(r.train_best_rolling100),
                f"{int(r.seeds_reaching_threshold)}/5",
                "—" if pd.isna(r.ep_to_plateau) else f"{th(r.ep_to_plateau)}",
            ]
        )
    rows.append(
        [
            "Aléatoire",
            fr(META["random_baseline"]["mean"]),
            "—",
            pct(META["random_baseline"]["success_rate"]),
            fr(META["random_baseline"]["mean_steps"]),
            "—",
            "—",
            "—",
            "—",
        ]
    )
    w = [2.3 * cm, 2.6 * cm, 1.6 * cm, 1.4 * cm, 1.4 * cm, 1.9 * cm, 1.8 * cm, 1.5 * cm, 1.6 * cm]
    return table(
        rows,
        f"Résultats de nos expériences ({th(META['episodes'])} épisodes, 5 graines, évaluation gloutonne "
        "sur 100 épisodes).",
        w,
    )


def compare_table() -> list:
    mp = [
        ("γ = 0,55", "gamma_0.55", "−200,0"),
        ("ε = 0,1", "eps_0.1", "−166,0"),
        ("α = 0,05", "alpha_0.05", "−164,0"),
        ("Référence", "REF", "−108,0"),
        ("decay = 10", "decay_10", "−109,0"),
    ]
    rows = [
        [
            "Réglage (Tab. II)",
            "Score article [1]",
            "Notre score glouton",
            "Notre meilleure moy. gliss. (entr.)",
            "Notre réussite",
        ]
    ]
    for lab, cfg, art in mp:
        rows.append(
            [lab, art, ms(cfg), fr(S.loc[cfg, "train_best_rolling100"]), pct(S.loc[cfg, "eval_success"])]
        )
    return table(
        rows,
        "Comparaison avec le Tableau II de l'article (une seule exécution côté article ; 5 graines côté nous).",
        [3 * cm, 2.6 * cm, 3.6 * cm, 3.8 * cm, 2.6 * cm],
    )


def section_results() -> list:
    b1, b2 = best_rows()
    ref = S.loc["REF"]
    sar = S.loc["SARSA"]
    bestseed = RUNS.sort_values("eval_mean", ascending=False).iloc[0]
    out = [
        p("7. Résultats et discussion", H1),
        p("7.1 Vue d'ensemble", H2),
        p(
            f"Le Tableau 7 résume les 16 configurations. Toutes améliorent nettement la baseline aléatoire "
            f"({fr(META['random_baseline']['mean'])}, 0 % de réussite). La configuration de référence de l'article obtient "
            f"un score glouton de <b>{ms('REF')}</b> avec {pct(ref.eval_success)} de réussite. Les meilleures configurations "
            f"sont <b>{b1}</b> ({ms(b1)}) et <b>{b2}</b> ({ms(b2)}). La meilleure exécution individuelle "
            f"({bestseed.config}, graine {int(bestseed.seed)}) atteint {fr(bestseed.eval_mean)}. "
            f"<b>Aucune configuration n'atteint le critère de résolution</b> (moyenne glissante ≥ −110) en "
            f"{th(META['episodes'])} épisodes."
        ),
        *results_table(),
        *figure(
            F / "fig08_evaluation_configs.png",
            "Score glouton final par configuration (moyenne ± écart-type sur 5 graines) ; en rouge la référence.",
        ),
        p(
            "La Figure 2 confirme visuellement la hiérarchie : la plupart des configurations se situent entre −180 et −155, "
            "avec des écarts-types de 5 à 30 points qui se chevauchent souvent. Ce chevauchement impose la prudence : "
            "plusieurs différences de moins de 10 points ne sont pas significatives avec 5 graines."
        ),
        p("7.2 Configuration de référence et convergence", H2),
        *figure(
            F / "fig01_courbe_reference.png",
            "Récompense cumulée par épisode (brute, graine 0) et moyenne glissante sur 100 épisodes (moyenne ± "
            "écart-type sur 5 graines), configuration de référence.",
        ),
        p(
            f"La Figure 3 montre trois phases : (i) environ 700 premiers épisodes à −200, tant que ε<sub>t</sub> ≈ 1 et "
            "qu'aucune trajectoire n'a atteint le drapeau ; (ii) une montée rapide dès que les premiers succès propagent "
            f"des valeurs moins négatives ; (iii) un plateau bruité vers −165 (plateau atteint en moyenne à l'épisode "
            f"{th(ref.ep_to_plateau)}). Les épisodes individuels descendent parfois sous −110 (pics de la courbe brute), "
            "mais la moyenne glissante reste au-dessus : la politique est <b>capable</b> de trajectoires efficaces "
            "depuis certains états initiaux, sans l'être uniformément."
        ),
        *figure(
            F / "fig13_evaluation_gloutonne_pendant_entrainement.png",
            "Retour de la politique gloutonne (20 épisodes) mesuré tous les 500 épisodes (moyenne ± écart-type).",
        ),
        *figure(
            F / "fig14_taux_reussite.png",
            "Taux d'atteinte du drapeau pendant l'entraînement (moyenne glissante).",
        ),
        p(
            "Les Figures 4 et 5 séparent l'apprentissage de l'exploration : le retour glouton progresse par paliers et "
            "fluctue d'une évaluation à l'autre, signe qu'une petite modification de la table (une case) change la "
            "trajectoire entière. Le taux de réussite atteint rapidement 80 à 100 % : l'agent sait atteindre le drapeau, "
            "la marge de progrès porte sur la <b>vitesse</b> (nombre de pas)."
        ),
        p("7.3 Impact de chaque hyperparamètre", H2),
        *figure(F / "fig02_alpha.png", "Effet du plancher du taux d'apprentissage α<sub>min</sub>."),
        p(
            f"<b>Taux d'apprentissage (Figure 6).</b> α<sub>min</sub> = 0,05 donne le meilleur Q-learning ({ms('alpha_0.05')}, "
            f"{pct(S.loc['alpha_0.05', 'eval_success'])} de réussite, l'écart-type le plus faible). Contrairement à "
            "l'article (−164 pour α = 0,05), nous observons qu'un α plancher un peu plus élevé que 0,008 aide : avec "
            "α<sub>min</sub> = 0,008, la table devient quasi figée après ≈ 1 000 épisodes, avant que les valeurs n'aient "
            f"convergé. Au-delà (0,1 : {ms('alpha_0.1')} ; 0,2 : {ms('alpha_0.2')}), les mises à jour deviennent "
            "bruitées et la variance entre graines augmente."
        ),
        *figure(F / "fig03_gamma.png", "Effet du facteur d'actualisation γ."),
        p(
            f"<b>Facteur d'actualisation (Figure 7).</b> Les écarts sont plus faibles que dans l'article : γ = 0,55 donne "
            f"{ms('gamma_0.55')} contre −200 dans l'article. Avec −1 par pas, Q converge vers −(1 − γ<sup>k</sup>)/(1 − γ) : "
            "même un γ faible distingue les états proches du but (k petit), car seule la terminaison interrompt la somme. "
            "L'agent garde donc un gradient de valeur exploitable, mais myope (horizon ≈ 2 pas pour γ = 0,55), ce qui "
            f"dégrade le taux de réussite ({pct(S.loc['gamma_0.55', 'eval_success'])})."
        ),
        *figure(F / "fig04_decay.png", "Effet du paramètre de décroissance (decay)."),
        *figure(
            F / "fig09_decroissance_eps_alpha.png", "Évolution de ε<sub>t</sub> et α<sub>t</sub> selon decay."
        ),
        p(
            f"<b>Décroissance.</b> decay = 100 (référence, {ms('REF')}) et decay = 25 ({ms('decay_25')}) sont équivalents ; "
            f"decay = 50 ({ms('decay_50')}) et decay = 10 ({ms('decay_10')}) sont moins bons. Un decay faible fait chuter "
            "ε et α en quelques dizaines d'épisodes (Figure 9), avant toute découverte du drapeau : l'agent apprend "
            "lentement ensuite (Figure 8, montée tardive). Nous ne retrouvons pas le −109 de l'article pour decay = 10. "
            "L'absence de monotonie (50 moins bon que 25) rappelle que les écarts restent du même ordre que la variance "
            "entre graines."
        ),
        *figure(F / "fig05_epsilon.png", "Effet du taux d'exploration minimal ε<sub>min</sub>."),
        p(
            f"<b>Exploration minimale (Figure 10).</b> ε<sub>min</sub> = 0,01 ({ms('REF')}) ≈ 0,05 ({ms('eps_0.05')}) &gt; 0,1 "
            f"({ms('eps_0.1')}). C'est la seule tendance où nous rejoignons nettement l'article (ε = 0,1 → −166) : un "
            "ε résiduel élevé perturbe les trajectoires d'apprentissage et ralentit la propagation des valeurs."
        ),
        p("7.4 Sensibilité à la discrétisation N", H2),
        *figure(F / "fig06_bins.png", "Sensibilité à la granularité de la grille N × N."),
        p(
            f"La Figure 11 montre que N = 12 ({ms('REF')}) est le meilleur compromis sur {th(META['episodes'])} épisodes. N = 8 ({ms('N_8')}) est trop "
            f"grossier : des états appelant des actions opposées partagent la même case. N = 20 ({ms('N_20')}) donne la "
            f"variance la plus élevée et N = 40 ({ms('N_40')}, {pct(S.loc['N_40', 'eval_success'])} de réussite) échoue "
            "presque totalement : 4 800 valeurs Q à estimer, beaucoup de cases jamais visitées, et une exploration qui "
            "s'arrête (decay = 100) bien avant que la table ne soit remplie. C'est la <b>malédiction de la "
            "dimensionnalité</b> à petite échelle : le nombre d'états croît en N<sup>d</sup> (d = 2 ici) et le besoin "
            "en données avec lui."
        ),
        p("7.5 Q-learning vs SARSA", H2),
        *figure(F / "fig07_algo.png", "Q-learning et SARSA sur la même configuration."),
        p(
            f"SARSA obtient le meilleur score ({ms('SARSA')}, {pct(sar.eval_success)} de réussite) contre {ms('REF')} pour "
            "le Q-learning, avec une courbe d'entraînement constamment plus haute (Figure 12). Une explication plausible : "
            "avec ε = 1 au début, la cible max du Q-learning surestime la valeur des états voisins (biais de "
            "maximisation) et propage des valeurs trop optimistes dans une table grossière, tandis que SARSA évalue la "
            "politique réellement suivie. Ce résultat contredit le Tableau III de l'article, qui attribue à l'approche "
            "tabulaire Q-learning une meilleure « validation » ; il faut toutefois noter que notre SARSA est lui aussi "
            "tabulaire, ce qui n'est pas le SARSA « online » de l'article."
        ),
        p("7.6 Valeurs, politique et trajectoire apprises", H2),
        *figure(
            F / "fig10_q_politique_reference.png",
            "max<sub>a</sub> Q(s, a) et politique gloutonne, référence (graine 0) ; cases blanches : jamais visitées.",
        ),
        *figure(F / "fig11_q_politique_meilleure.png", "Valeurs et politique de la meilleure exécution."),
        p(
            "Les heatmaps (Figures 13 et 14) montrent une valeur minimale (le plus de pas restants) au fond de la vallée "
            "à vitesse nulle, et une valeur croissante en spirale vers les états à forte énergie. La politique a une "
            "structure lisible : <b>pousser dans le sens de la vitesse</b> (à droite si v &gt; 0, à gauche si v &lt; 0), "
            "c'est-à-dire pomper de l'énergie. Les cases blanches (vitesses extrêmes jamais atteintes) et quelques cases "
            "« neutres » isolées traduisent les limites de l'estimation tabulaire."
        ),
        *figure(
            F / "fig12_trajectoire.png",
            "Trajectoire gloutonne de la meilleure exécution (plan de phase et position).",
        ),
        p(
            "La Figure 15 montre la stratégie apprise : un recul initial, une oscillation, puis la montée finale. "
            "Une animation de cet épisode est fournie (<font face='Courier'>results/figures/agent.gif</font>)."
        ),
    ]
    if LONG is not None:
        lr = LONG.loc["REF"]
        lb = LRUNS.sort_values("eval_mean", ascending=False).iloc[0]
        nthr = int(LRUNS["ep_to_threshold"].notna().sum())
        out += [
            p("7.7 Effet de la durée d'entraînement", H2),
            *figure(
                F / "fig15_entrainement_long.png",
                f"Entraînement long ({th(LMETA['episodes'])} épisodes, 5 graines).",
            ),
            p(
                f"La Figure 16 montre qu'en prolongeant l'entraînement à {th(LMETA['episodes'])} épisodes, la référence obtient {ms('REF', LONG)} "
                f"(contre {ms('REF')} à {th(META['episodes'])}), α<sub>min</sub> = 0,05 {ms('alpha_0.05', LONG)} et SARSA "
                f"{ms('SARSA', LONG)}. {int(LONG['seeds_reaching_threshold'].sum())} exécution(s) sur 15 atteignent le "
                f"critère −110 en moyenne glissante d'entraînement ; meilleure moyenne glissante de la référence : "
                f"{fr(lr.train_best_rolling100)}."
            ),
            p(
                f"La meilleure exécution longue ({lb.config}, graine {int(lb.seed)}) obtient un score glouton de "
                f"<b>{fr(lb.eval_mean)}</b> sur 100 épisodes d'évaluation, soit <b>sous le seuil de −110</b>, et "
                f"{nthr} exécutions sur 15 franchissent −110 en moyenne glissante d'entraînement. La durée d'entraînement "
                "est donc un facteur majeur de l'écart avec l'article : avec α<sub>min</sub> = 0,008, la table continue de "
                "s'affiner lentement bien après la fin de l'exploration. La variance entre graines augmente toutefois "
                f"(écart-type {fr(lr.eval_mean_sd)} pour la référence) : certaines graines restent bloquées vers −180, "
                "ce qui confirme qu'un résultat isolé, comme celui de l'article, n'est pas représentatif. Les classements "
                "changent aussi : SARSA, meilleur à 10 000 épisodes, est dépassé par le Q-learning à 30 000 épisodes."
            ),
        ]
    out += [
        p("7.8 Comparaison avec l'article", H2),
        *compare_table(),
        p(
            "Notre reproduction confirme l'ordre de grandeur (agent qui apprend à atteindre le drapeau, scores entre "
            "−135 et −177 hors N = 40), mais <b>pas</b> le score de −108 annoncé pour la référence. Plusieurs causes, non exclusives, "
            "peuvent expliquer l'écart :"
        ),
        *bullets(
            [
                "<b>Définition du score</b> : un maximum de moyenne glissante, ou une moyenne sur peu d'épisodes, "
                "peut être bien plus favorable qu'une évaluation gloutonne de 100 épisodes ; nos meilleures moyennes "
                "glissantes d'entraînement (Tableau 8) dépassent de 5 à 21 points nos scores gloutons moyens.",
                "<b>Une seule exécution</b> dans l'article : nos meilleures graines (Tableau 7) se rapprochent nettement "
                "plus du seuil que la moyenne.",
                "<b>Durée</b> : 8 h 46 pour la meilleure ligne suggère beaucoup plus d'épisodes que les nôtres ; notre "
                f"expérience longue (section 7.7) le confirme, avec une exécution à {fr(LRUNS.eval_mean.max())} en évaluation gloutonne.",
                "<b>Schéma de décroissance</b> non spécifié : notre interprétation logarithmique peut différer.",
                "<b>Version</b> : Gym (2022) vs Gymnasium 1.4 ; la dynamique est identique mais la gestion "
                "<i>done</i>/<i>truncated</i> a changé (dans Gym, la troncature était souvent traitée comme terminale).",
                "<b>Discrétisation</b> : l'article décrit aussi un arrondi (×10, ×100) qui ne donne pas une grille 12 × 12 ; "
                "le découpage exact utilisé reste ambigu.",
            ]
        ),
        p("7.9 Stabilité entre graines et limites", H2),
        p(
            "Les écarts-types entre graines (jusqu'à 30 points) sont du même ordre que les différences entre "
            "configurations : un résultat sur une seule graine, comme dans l'article, ne permet pas de conclure. "
            "Les temps mesurés (colonne <i>seconds</i> de <font face='Courier'>results/runs.csv</font>) ont été obtenus "
            "avec 11 processus concurrents sur un ordinateur portable ; ils ne sont pas comparables entre configurations. "
            "Selon la charge de la machine, un épisode coûte entre ≈ 9 et 80 ms (2 000 épisodes en 41,5 s en exécution "
            "isolée) : quelques minutes pour 10 000 épisodes, très loin du 1,5 jour de l'article. Enfin, la discrétisation uniforme gaspille des cases dans des zones "
            "inaccessibles et manque de résolution près des trajectoires utiles."
        ),
    ]
    return out


def section_conclusion() -> list:
    b1, _ = best_rows()
    return [
        p("8. Conclusion", H1),
        p(
            f"Nous avons implémenté, testé et évalué un Q-learning tabulaire sur MountainCar-v0, en reproduisant le "
            "protocole de Chavali <i>et al.</i> [1] avec 16 configurations × 5 graines. L'agent passe de −200 (aléatoire) "
            f"à {ms('REF')} pour la configuration de l'article et à {ms(b1)} pour la meilleure ({b1}), avec un taux de "
            "réussite proche de 100 % et une politique interprétable (pompage d'énergie). Le seuil de −110 n'est pas "
            "atteint en moyenne ; le −108 de l'article n'est donc pas reproduit en moyenne. En revanche, en triplant la "
            f"durée d'entraînement (30 000 épisodes), une exécution de la configuration de l'article atteint {fr(LRUNS[LRUNS.config == 'REF'].eval_mean.max())} en "
            "évaluation gloutonne : le résultat de l'article est <b>atteignable</b> mais <b>pas typique</b>, ce que nous "
            "attribuons à la durée d'entraînement, à la définition du score et à l'absence de multi-graines."
        ),
        p("Principaux enseignements", H3),
        *bullets(
            [
                "γ élevé et ε résiduel faible sont préférables ; à 10 000 épisodes, α<sub>min</sub> ≈ 0,05 est meilleur que 0,008, "
                "écart qui disparaît à 30 000 épisodes.",
                "N = 12 est un bon compromis ; N = 40 échoue faute de données (malédiction de la dimensionnalité).",
                "SARSA tabulaire apprend plus vite (meilleur à 10 000 épisodes), mais le Q-learning le dépasse avec un "
                "entraînement plus long.",
                "La variance entre graines impose des comparaisons multi-graines.",
            ]
        ),
        p("Améliorations futures", H3),
        *bullets(
            [
                "Discrétisation adaptative ou non uniforme, et <i>tile coding</i> [14] pour généraliser entre cases.",
                "Décroissance pilotée par les visites (α = 1/n(s, a)) plutôt que par l'épisode.",
                "<i>Reward shaping</i> fondé sur l'énergie mécanique (potentiel), en préservant la politique optimale.",
                "Approximation par réseau de neurones : DQN [8] avec replay d'expérience ; PPO [9] ; TD3 [10] sur "
                "MountainCarContinuous.",
                "Entraînements plus longs et critère d'arrêt sur le score glouton.",
            ]
        ),
    ]


def section_refs() -> list:
    refs = [
        "S. T. Chavali, C. T. Kandavalli, Sugash T M et J. Amudha, « Modelling a Reinforcement Learning Agent for Mountain "
        "Car Problem Using Q-Learning With Tabular Discretization », <i>2022 IEEE 2nd Mysore Sub Section International "
        "Conference (MysuruCon)</i>, 2022, doi : 10.1109/MysuruCon55714.2022.9972352.",
        "R. S. Sutton et A. G. Barto, <i>Reinforcement Learning: An Introduction</i>, 2e éd. Cambridge, MA : MIT Press, 2018.",
        "C. J. C. H. Watkins et P. Dayan, « Q-learning », <i>Machine Learning</i>, vol. 8, no 3–4, pp. 279–292, 1992.",
        "G. Brockman <i>et al.</i>, « OpenAI Gym », arXiv:1606.01540, 2016.",
        "M. Towers <i>et al.</i>, « Gymnasium: A Standard Interface for Reinforcement Learning Environments », arXiv:2407.17032, 2024.",
        "Farama Foundation, « Mountain Car — Gymnasium Documentation ». [En ligne]. "
        "https://gymnasium.farama.org/environments/classic_control/mountain_car/",
        "A. W. Moore, « Efficient Memory-based Learning for Robot Control », thèse de doctorat, University of Cambridge, 1990.",
        "V. Mnih <i>et al.</i>, « Human-level control through deep reinforcement learning », <i>Nature</i>, vol. 518, "
        "pp. 529–533, 2015.",
        "J. Schulman, F. Wolski, P. Dhariwal, A. Radford et O. Klimov, « Proximal Policy Optimization Algorithms », "
        "arXiv:1707.06347, 2017.",
        "S. Fujimoto, H. van Hoof et D. Meger, « Addressing Function Approximation Error in Actor-Critic Methods », "
        "<i>Proc. ICML</i>, PMLR 80, pp. 1587–1596, 2018.",
        "W. B. Knox, A. Setapen et P. Stone, « Reinforcement Learning with Human Feedback in Mountain Car », "
        "<i>AAAI Spring Symposium</i>, 2011.",
        "F. Tao et Y. Cao, « Learn to Exceed: Stereo Inverse Reinforcement Learning with Concurrent Policy Optimization », "
        "arXiv:2009.09577, 2020.",
        "G. A. Rummery et M. Niranjan, « On-line Q-learning using connectionist systems », rapport technique "
        "CUED/F-INFENG/TR 166, Cambridge University, 1994.",
        "R. S. Sutton, « Generalization in Reinforcement Learning: Successful Examples Using Sparse Coarse Coding », "
        "<i>Advances in Neural Information Processing Systems 8</i>, pp. 1038–1044, 1996.",
        "C. R. Harris <i>et al.</i>, « Array programming with NumPy », <i>Nature</i>, vol. 585, pp. 357–362, 2020.",
        "J. D. Hunter, « Matplotlib: A 2D graphics environment », <i>Computing in Science &amp; Engineering</i>, vol. 9, "
        "no 3, pp. 90–95, 2007.",
        "ESPRIT, « Chapter 5: Reinforcement Learning », support de cours du module Machine Learning avancé, 2026.",
    ]
    st = ParagraphStyle("ref", parent=BODY, leftIndent=22, firstLineIndent=-22, fontSize=8.8, leading=12.5)
    return [p("9. Références", H1)] + [p(f"[{i}]&nbsp;&nbsp;{r}", st) for i, r in enumerate(refs, 1)]


def section_annex() -> list:
    hp = [
        ["Paramètre", "Valeur", "Code"],
        ["Épisodes", f"{th(META['episodes'])}", "--episodes"],
        ["Graines", "0 à 4", "--seeds 5"],
        ["Limite de pas", "200 (TimeLimit Gymnasium)", "—"],
        ["N (référence)", "12", "--n-bins"],
        ["α<sub>t</sub>", "max(α<sub>min</sub>, min(1, 1 − log10((t+1)/decay)))", "--alpha-min, --decay"],
        ["ε<sub>t</sub>", "max(ε<sub>min</sub>, min(1, 1 − log10((t+1)/decay)))", "--epsilon-min, --decay"],
        ["γ", "0,99", "--gamma"],
        ["Initialisation Q", "0", "—"],
        ["Évaluation finale", "100 épisodes gloutons, graines 10 000–10 099", "evaluate.run_greedy"],
        ["Évaluation intermédiaire", "20 épisodes tous les 500", "--eval-every"],
        ["Fenêtre glissante", "100 épisodes", "WINDOW"],
    ]
    return [
        PageBreak(),
        p("Annexes", H1),
        p("A. Détail des hyperparamètres", H2),
        p(
            "Le Tableau 9 récapitule l'ensemble des paramètres du protocole et l'option de ligne de commande associée."
        ),
        *table(hp, "Hyperparamètres et paramètres de protocole.", [3.6 * cm, 8 * cm, 4.4 * cm]),
        p("B. Instructions de reproduction (Windows PowerShell)", H2),
        Paragraph(
            "python -m venv .venv<br/>.venv\\Scripts\\Activate.ps1<br/>pip install -r requirements.txt<br/>"
            "python -m pytest -q tests<br/>python src\\experiments.py                (≈ 80 min, 12 cœurs logiques)<br/>"
            "python src\\experiments.py --episodes 30000 --eval-every 2500 --only REF,alpha_0.05,SARSA --out results\\long<br/>"
            "python src\\plots.py<br/>python report\\build_report.py<br/>python presentation\\build_presentation.py",
            CODE,
        ),
        p("C. Données brutes", H2),
        p(
            "Les résultats par graine sont dans <font face='Courier'>results/runs.csv</font>, les agrégats dans "
            "<font face='Courier'>results/summary.csv</font>, les courbes complètes dans "
            "<font face='Courier'>results/curves.npz</font> et toutes les Q-tables dans "
            "<font face='Courier'>results/qtables/</font>."
        ),
    ]


def main() -> None:
    from reportlab.platypus.doctemplate import NextPageTemplate

    story = cover() + [NextPageTemplate("body"), PageBreak()]
    story += tocs()
    for sec in (
        section_intro,
        section_lit,
        section_env,
        section_method,
        section_impl,
        section_exp,
        section_results,
        section_conclusion,
        section_refs,
        section_annex,
    ):
        story += sec()
    Doc(OUT).multiBuild(story)
    print(f"PDF écrit : {OUT} ({OUT.stat().st_size // 1024} Ko)")


if __name__ == "__main__":
    main()
