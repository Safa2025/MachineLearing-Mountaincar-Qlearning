"""Construit presentation/Presentation_Projet3_QLearning_MountainCar.pptx à partir du template.

Usage : python presentation/build_presentation.py
Le template « Ethics of Artificial Intelligence.pptx » (presentation/template/) fournit fonds, polices
(Oswald / Montserrat), décors et barre de navigation ; tous les chiffres sont lus dans results/.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.util import Inches

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pptx_tools import (
    add_fade_animations,
    add_picture_fit,
    add_textbox,
    add_transition,  # noqa: E402
    delete,
    place,
    reorder,
    set_text,
    shape_by_id,
    translate_nav,
)

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "results" / "figures"
TEMPLATE = ROOT / "presentation" / "template" / "Ethics of Artificial Intelligence.pptx"
OUT = ROOT / "presentation" / "Presentation_Projet3_QLearning_MountainCar.pptx"
S = pd.read_csv(R / "summary.csv").set_index("config")
META = json.loads((R / "meta.json").read_text(encoding="utf-8"))
LONG = (
    pd.read_csv(R / "long" / "summary.csv").set_index("config")
    if (R / "long" / "summary.csv").exists()
    else None
)
TEAM = [
    ("Jelassi Safa", "JS"),
    ("Heni Mohamed Aziz", "HM"),
    ("Kerkeni Mohamed Nassim", "KM"),
    ("Belarbi Mohamed Aziz", "BM"),
    ("Abbes Yasmine", "AY"),
    ("Mabrouk Aya", "MA"),
]
# ordre des diapositives du template (1-indexé) réutilisées
ORDER = [1, 14, 2, 3, 6, 9, 8, 15, 16, 4, 12, 17, 13, 5, 11, 10, 7, 19, 18]
CYAN = "7FE0FF"
EP = f"{META['episodes']:,}".replace(",", " ")


def th(x: float) -> str:
    """Entier avec espace comme séparateur de milliers."""
    return f"{x:,.0f}".replace(",", " ")


def fr(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def ms(cfg: str, df=S) -> str:
    return f"{fr(df.loc[cfg, 'eval_mean'])} ± {fr(df.loc[cfg, 'eval_mean_sd'])}"


def pct(x: float) -> str:
    return f"{x * 100:.0f} %"


class Deck:
    def __init__(self) -> None:
        self.prs = Presentation(str(TEMPLATE))
        reorder(self.prs, [i - 1 for i in ORDER])
        self.slides = list(self.prs.slides)
        self.anim: dict[int, list[int]] = {}
        self.nav_src = self.slides[3]

    def s(self, k: int):
        return self.slides[k - 1]

    def txt(self, k: int, sid: int, lines, size=None, anim=True, **kw):
        sh = shape_by_id(self.s(k), sid)
        set_text(sh, lines, size=size, **kw)
        if anim:
            self.anim.setdefault(k, []).append(sid)
        return sh

    def add(self, k: int, shape, anim=True):
        if anim:
            self.anim.setdefault(k, []).append(shape.shape_id)
        return shape

    def pic(self, k, path, left, t, w, h, anim=True):
        return self.add(k, add_picture_fit(self.s(k), str(path), left, t, w, h), anim)

    def box(
        self,
        k,
        lines,
        left,
        t,
        w,
        h,
        size=16,
        color="FFFFFF",
        font="Montserrat",
        bold=False,
        anim=True,
        align=None,
    ):
        return self.add(k, add_textbox(self.s(k), lines, left, t, w, h, size, color, font, bold, align), anim)

    def kill(self, k, *ids):
        for sid in ids:
            delete(shape_by_id(self.s(k), sid))

    def copy_nav(self, k):
        """Copie barre de navigation et logo d'une diapositive standard."""
        for sh in self.nav_src.shapes:
            name = sh.text_frame.text.strip() if sh.has_text_frame else ""
            if name in ("HOME", "ABOUT", "SERVICE", "CONTACT", "LOGO") or sh.shape_id == 614:
                el = copy.deepcopy(sh._element)
                ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
                for blip in el.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip"):
                    part = self.nav_src.part.related_part(blip.get(ns))
                    blip.set(ns, self.s(k).part.relate_to(part, RT.IMAGE))
                self.s(k).shapes._spTree.append(el)


LRUNS = pd.read_csv(R / "long" / "runs.csv") if LONG is not None else None
LONGTXT = (
    f"Avec 30 000 épisodes : réf. {ms('REF', LONG)}, meilleure graine {fr(LRUNS.eval_mean.max())} (< −110)."
    if LONG is not None
    else ""
)


def build() -> Deck:
    d = Deck()
    ref, sar = S.loc["REF"], S.loc["SARSA"]
    rnd = META["random_baseline"]

    # 1. Titre
    d.txt(
        1, 418, ["APPRENTISSAGE PAR", "RENFORCEMENT :", "Q-LEARNING TABULAIRE", "SUR MOUNTAINCAR-V0"], size=50
    )
    place(shape_by_id(d.s(1), 418), 1.12, 2.55, 10.6, 3.6)
    d.txt(
        1,
        419,
        ["Machine Learning avancé · Projet 3 · ESPRIT · 2026/2027", "Encadrante : Setti Ghada"],
        size=17,
    )
    place(shape_by_id(d.s(1), 419), 1.12, 6.35, 9.5, 0.95)
    d.txt(1, 420, "PROJET 3", anim=False)
    place(shape_by_id(d.s(1), 414), 1.12, 7.55)
    place(shape_by_id(d.s(1), 420), 1.71, 8.0)
    d.box(
        1,
        [" · ".join(n for n, _ in TEAM[:3]), " · ".join(n for n, _ in TEAM[3:])],
        2.45,
        8.95,
        10.0,
        1.0,
        size=17,
        color="CDEFFF",
    )

    # 2. Membres
    s2 = d.s(2)
    d.txt(2, 1538, ["ÉQUIPE", "PROJET 3"], size=30)
    label_ids = [(1529, 1535), (1526, 1532), (1527, 1533), (1530, 1536), (1528, 1534), (1531, 1537)]
    icon_ids = [1539, 1540, 1544, 1541, 1543, 1542]
    for (name, ini), (h, b), ic in zip(TEAM, label_ids, icon_ids):
        d.txt(2, h, name.upper(), size=24)
        delete(shape_by_id(s2, b))
        pic = shape_by_id(s2, ic)
        cx, cy = pic.left + pic.width // 2, pic.top + pic.height // 2
        delete(pic)
        tb = add_textbox(s2, ini, 0, 0, 1.3, 0.6, size=22, font="Oswald", bold=True, align=PP_ALIGN.CENTER)
        tb.left, tb.top = cx - Inches(0.65), cy - Inches(0.36)
        d.add(2, tb)
    for h, b in label_ids:
        sh = shape_by_id(s2, h)
        sh.text_frame.word_wrap = False
    place(shape_by_id(s2, 1527), 13.18, 3.66)
    d.box(2, ["PRÉSENTATION", "DES MEMBRES"], 1.12, 1.3, 5.5, 1.8, size=40, font="Oswald", color=CYAN)

    # 3. Sommaire
    d.txt(3, 559, "SOMMAIRE")
    for sid, num in ((560, "01"), (561, "02"), (562, "03")):
        d.txt(3, sid, num, anim=False)
    parts = [
        (
            555,
            556,
            "CONTEXTE",
            [
                "01  Problématique et objectifs",
                "02  Article et travaux connexes",
                "03  Environnement MountainCar",
            ],
        ),
        (553, 554, "APPROCHE", ["04  Méthodologie proposée", "05  Implémentation et architecture"]),
        (
            557,
            558,
            "RÉSULTATS",
            ["06  Résultats expérimentaux", "07  Discussion", "08  Conclusion et références"],
        ),
    ]
    for h, b, title, lines in parts:
        d.txt(3, h, title, size=32)
        sh = d.txt(3, b, lines, size=20)
        sh.width = Inches(5.3)
        sh.height = Inches(1.3)
        sh.text_frame.word_wrap = True

    # 4. Problématique et objectifs
    d.txt(4, 620, ["PROBLÉMATIQUE", "ET OBJECTIFS"], size=60)
    place(shape_by_id(d.s(4), 620), 1.66, 1.75, 7.5, 2.1)
    d.txt(
        4,
        621,
        [
            "Une voiture sous-motorisée doit prendre de l'élan pour atteindre le drapeau : "
            "récompense −1 par pas, aucun signal intermédiaire.",
            "",
            "▸ État continu (position, vitesse) → Q-learning tabulaire ?",
            "▸ Reproduire l'article : N = 12, 4 groupes d'hyperparamètres",
            "▸ Mesurer : récompense cumulée, convergence, réussite, 5 graines",
            "▸ Comparer : aléatoire, SARSA, sensibilité à N",
        ],
        size=23,
    )
    place(shape_by_id(d.s(4), 621), 1.66, 4.05, 7.3, 5.6)

    # 5. Article et travaux connexes
    d.txt(5, 881, "ARTICLE ET TRAVAUX CONNEXES", size=66)
    cards = [
        (
            882,
            886,
            "ARTICLE DE RÉFÉRENCE",
            "Chavali et al., IEEE MysuruCon 2022 : Q-learning + grille 12 × 12, meilleur score −108 (seuil −110)",
            3.76,
            4.3,
        ),
        (
            883,
            887,
            "TRAVAUX CONNEXES",
            "RPCL / behavior cloning (Tao & Cao) · TAMER et SARSA(λ) (Knox et al.) · DQN",
            13.6,
            4.3,
        ),
        (
            884,
            888,
            "FONDEMENTS",
            "Watkins & Dayan 1992 (Q-learning) · Sutton & Barto 2018 · OpenAI Gym → Gymnasium",
            3.76,
            7.75,
        ),
        (
            885,
            889,
            "LIMITES RELEVÉES",
            "Score non défini · une seule exécution · decay non formalisé · Tableau III qualitatif",
            13.6,
            7.75,
        ),
    ]
    for h, b, title, body, x, y in cards:
        d.txt(5, h, title, size=24)
        place(shape_by_id(d.s(5), h), x, y - 0.05, 4.9, 0.55)
        shape_by_id(d.s(5), h).text_frame.word_wrap = False
        d.txt(5, b, body, size=18)
        place(shape_by_id(d.s(5), b), x, y + 0.55, 4.6, 1.6)

    # 6. Environnement
    d.txt(6, 1103, "ENVIRONNEMENT : MOUNTAINCAR-V0", size=66)
    env = [
        (
            1116,
            1120,
            "ÉTAT CONTINU (2D)",
            "position ∈ [−1,2 ; 0,6] · vitesse ∈ [−0,07 ; 0,07] ; départ x ∈ [−0,6 ; −0,4], v = 0",
        ),
        (
            1117,
            1121,
            "3 ACTIONS DISCRÈTES",
            "0 : accélérer à gauche · 1 : ne rien faire · 2 : accélérer à droite",
        ),
        (1118, 1122, "RÉCOMPENSE", "−1 à chaque pas · « résolu » si moyenne sur 100 épisodes ≥ −110"),
        (
            1119,
            1123,
            "FIN D'ÉPISODE",
            "x ≥ 0,5 et v ≥ 0 → terminated · 200 pas → truncated (Gymnasium 1.4.0)",
        ),
    ]
    for h, b, title, body in env:
        d.txt(6, h, title, size=26)
        sh = d.txt(6, b, body, size=19)
        sh.width = Inches(7.0)
        sh.height = Inches(1.2)

    # 7. Méthodologie
    d.txt(7, 1065, ["Q-LEARNING", "TABULAIRE"], size=40)
    meth = [
        (
            1064,
            1068,
            "MISE À JOUR DE BELLMAN (TD)",
            "Q(s,a) ← Q(s,a) + α [ r + γ·maxₐ′ Q(s′,a′) − Q(s,a) ] ; cible = r si terminated",
        ),
        (
            1066,
            1069,
            "DISCRÉTISATION 12 × 12",
            "binning uniforme (np.digitize) → 144 états × 3 actions = 432 valeurs Q",
        ),
        (
            1067,
            1070,
            "ε-GREEDY + DÉCROISSANCE",
            "εₜ, αₜ = max(min, min(1, 1 − log₁₀((t+1)/decay))) ; planchers 0,01 et 0,008",
        ),
    ]
    for h, b, title, body in meth:
        sh = d.txt(7, h, title, size=28)
        sh.width = Inches(8.5)
        sh.text_frame.word_wrap = False
        sh = d.txt(7, b, body, size=18)
        sh.width = Inches(8.4)
        sh.height = Inches(1.0)
    d.kill(7, 1071)
    d.box(7, "MÉTHODOLOGIE PROPOSÉE", 1.12, 1.2, 9, 0.9, size=44, font="Oswald", color=CYAN)

    # 8. Implémentation
    d.txt(8, 1569, "IMPLÉMENTATION ET ARCHITECTURE", size=66)
    place(shape_by_id(d.s(8), 1569), 1.12, 1.9, 17.5, 1.1)
    impl = [
        (
            1570,
            1573,
            "ENV_UTILS · Q_LEARNING",
            "Gymnasium, graines, discrétisation ; agent Q-learning / SARSA",
        ),
        (
            1571,
            1574,
            "TRAIN · EVALUATE",
            "terminated vs truncated ; évaluation gloutonne ε = 0 sur 100 épisodes",
        ),
        (1572, 1575, "EXPERIMENTS · PLOTS", "16 configurations × 5 graines en parallèle → CSV, NPZ, figures"),
    ]
    for h, b, title, body in impl:
        d.txt(8, h, title, size=26)
        sh = d.txt(8, b, body, size=18)
        sh.width = Inches(5.2)
        sh.height = Inches(1.5)
    d.box(
        8,
        "Python 3.14 · Gymnasium 1.4.0 · NumPy · pandas · Matplotlib · pytest (15 tests)",
        1.12,
        3.15,
        17,
        0.5,
        size=19,
        color="CDEFFF",
    )

    # 9. Architecture (diapositive « image pleine page »)
    s9 = d.s(9)
    delete(shape_by_id(s9, 1615))
    bg = s9.shapes.add_shape(1, 0, 0, d.prs.slide_width, d.prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(0x2A, 0x0E, 0x4E)
    bg.line.fill.background()
    s9.shapes._spTree.remove(bg._element)
    s9.shapes._spTree.insert(2, bg._element)
    d.pic(9, F / "fig00_architecture.png", 1.2, 1.4, 17.6, 7.6)
    d.txt(9, 1619, "ARCHITECTURE DU CODE ET FLUX DE DONNÉES", size=40)
    place(shape_by_id(s9, 1619), 1.5, 9.6, 17, 1.2)
    shape_by_id(s9, 1619).text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    d.copy_nav(9)

    # 10. Courbe de référence
    d.txt(10, 674, "RÉSULTATS : COURBE D'APPRENTISSAGE", size=60)
    place(shape_by_id(d.s(10), 674), 1.12, 1.8, 17.5, 1.1)
    d.txt(
        10,
        675,
        "Configuration de l'article (N = 12, αmin = 0,008, γ = 0,99, εmin = 0,01, decay = 100) — "
        + EP
        + " épisodes × 5 graines",
        size=19,
    )
    place(shape_by_id(d.s(10), 675), 1.12, 3.0, 17.5, 0.5)
    delete(shape_by_id(d.s(10), 667))
    d.pic(10, F / "fig01_courbe_reference.png", 1.0, 4.0, 11.8, 6.7)
    d.box(
        10,
        [
            f"▸ Score glouton : {ms('REF')}",
            f"▸ Réussite : {pct(ref.eval_success)}",
            f"▸ Plateau ≈ épisode {th(ref.ep_to_plateau)}",
            "▸ Seuil −110 non atteint",
            f"▸ Aléatoire : {fr(rnd['mean'])}",
        ],
        13.2,
        4.6,
        5.8,
        4.5,
        size=23,
    )

    # 11. Hyperparamètres
    d.txt(11, 1341, "IMPACT DES HYPERPARAMÈTRES", size=66)
    place(shape_by_id(d.s(11), 1341), 1.2, 1.6, 17.5, 1.1)
    d.kill(11, 1330, 1331, 1332)
    figs = [
        (
            "fig02_alpha.png",
            "TAUX D'APPRENTISSAGE α",
            f"αmin = 0,05 : {ms('alpha_0.05')} — meilleur Q-learning",
        ),
        (
            "fig04_decay.png",
            "DÉCROISSANCE (DECAY)",
            f"decay = 10 : {ms('decay_10')} — exploration trop courte",
        ),
        ("fig06_bins.png", "DISCRÉTISATION N", f"N = 40 : {ms('N_40')} — trop d'états à visiter"),
    ]
    for (fn, head, body), x, h, b in zip(figs, (1.2, 7.35, 13.5), (1342, 1343, 1344), (1345, 1346, 1347)):
        d.pic(11, F / fn, x, 3.1, 6.0, 3.5)
        d.txt(11, h, head, size=24)
        place(shape_by_id(d.s(11), h), x, 6.9, 6.0, 0.55)
        shape_by_id(d.s(11), h).text_frame.word_wrap = False
        d.txt(11, b, body, size=18)
        place(shape_by_id(d.s(11), b), x, 7.5, 5.8, 1.3)
    d.box(
        11,
        f"γ = 0,55 : {ms('gamma_0.55')}  ·  εmin = 0,1 : {ms('eps_0.1')}  ·  référence : {ms('REF')}",
        1.2,
        9.3,
        17.5,
        0.6,
        size=19,
        color="CDEFFF",
    )

    # 12. Synthèse (barres)
    d.txt(12, 1635, ["SARSA :", f"{ms('SARSA')}"], size=58)
    place(shape_by_id(d.s(12), 1635), 1.4, 3.1, 8.0, 2.6)
    d.txt(
        12,
        1636,
        [
            f"Meilleur score glouton ({pct(sar.eval_success)} de réussite).",
            f"Q-learning αmin = 0,05 : {ms('alpha_0.05')}",
            f"Référence de l'article : {ms('REF')}",
            f"Aléatoire : {fr(rnd['mean'])} · aucune configuration ≥ −110",
        ],
        size=21,
    )
    place(shape_by_id(d.s(12), 1636), 1.4, 5.9, 7.8, 2.6)
    d.kill(12, 1628)
    d.pic(12, F / "fig08_evaluation_configs.png", 9.4, 2.6, 10.2, 6.4)
    d.box(12, "SYNTHÈSE DES 16 CONFIGURATIONS", 1.4, 1.6, 8.5, 0.9, size=40, font="Oswald", color=CYAN)

    # 13. Politique apprise
    d.kill(13, 1390)
    d.pic(13, F / "fig11_q_politique_meilleure.png", 0.6, 2.2, 11.6, 4.5)
    d.pic(13, F / "fig12_trajectoire.png", 0.6, 6.85, 11.6, 4.2)
    d.txt(13, 1397, ["POLITIQUE", "APPRISE"], size=60)
    place(shape_by_id(d.s(13), 1397), 12.78, 1.6, 6.2, 2.0)
    d.txt(
        13,
        1398,
        [
            "▸ Valeur minimale au fond de la vallée, à vitesse nulle",
            "▸ Règle apprise : pousser dans le sens de la vitesse (pompage d'énergie)",
            "▸ Épisode glouton : recul, oscillation, montée finale",
            "▸ Cases blanches : états jamais visités",
        ],
        size=22,
    )
    place(shape_by_id(d.s(13), 1398), 12.78, 3.9, 6.2, 5.5)

    # 14. Chiffres clés
    d.txt(14, 816, "RÉSULTATS CLÉS", size=66)
    keys = [
        (817, 820, "ALÉATOIRE", [f"{fr(rnd['mean'])}", f"{pct(rnd['success_rate'])} de réussite"]),
        (818, 821, "RÉFÉRENCE ARTICLE", [ms("REF"), f"{pct(ref.eval_success)} de réussite"]),
        (819, 822, "MEILLEUR : SARSA", [ms("SARSA"), f"{pct(sar.eval_success)} de réussite"]),
    ]
    for h, b, title, body in keys:
        sh = d.txt(14, h, title, size=26)
        sh.text_frame.word_wrap = False
        sh = d.txt(14, b, body, size=24)
        sh.height = Inches(1.4)
    d.box(
        14,
        "Score glouton moyen sur 100 épisodes d'évaluation, moyenne ± écart-type sur 5 graines",
        1.12,
        9.85,
        17.5,
        0.5,
        size=18,
        color="CDEFFF",
    )

    # 15. Comparaison avec l'article
    d.kill(15, 1320)
    d.txt(15, 1278, "COMPARAISON AVEC L'ARTICLE", size=66)
    place(shape_by_id(d.s(15), 1278), 1.12, 1.5, 17.5, 1.1)
    d.txt(15, 1286, ["ARTICLE [1]", "UNE SEULE EXÉCUTION"], size=30)
    d.txt(15, 1282, ["NOTRE REPRODUCTION", "5 GRAINES, ÉVAL. GLOUTONNE"], size=30)
    d.txt(
        15,
        1287,
        ["Référence : −108", "decay = 10 : −109", "α = 0,05 : −164", "ε = 0,1 : −166", "γ = 0,55 : −200"],
        size=22,
    )
    d.txt(
        15,
        1288,
        [
            f"Référence : {ms('REF')}",
            f"decay = 10 : {ms('decay_10')}",
            f"α = 0,05 : {ms('alpha_0.05')}",
            f"ε = 0,1 : {ms('eps_0.1')}",
            f"γ = 0,55 : {ms('gamma_0.55')}",
        ],
        size=22,
    )

    # 16. Discussion
    d.txt(16, 1219, "DISCUSSION ET LIMITES", size=66)
    d.txt(16, 1220, "POURQUOI PAS −108 ?", size=30)
    d.txt(
        16,
        1222,
        [
            "Score non défini, une seule graine, 8 h 46 d'entraînement,",
            "decay non formalisé, Gym 2022 vs Gymnasium 1.4.",
            LONGTXT,
        ],
        size=17,
    )
    d.txt(16, 1221, "LIMITES DE LA GRILLE", size=30)
    d.txt(
        16,
        1223,
        [
            f"N = 40 : {pct(S.loc['N_40', 'eval_success'])} de réussite (4 800 valeurs Q) ;",
            "écart-type entre graines jusqu'à 30 points.",
        ],
        size=17,
    )
    if (F / "fig15_entrainement_long.png").exists():
        d.kill(16, 1196)
        d.pic(16, F / "fig15_entrainement_long.png", 11.3, 3.4, 8.3, 5.2)
        d.box(
            16, "Entraînement long : 30 000 épisodes, 5 graines", 11.3, 8.7, 8.3, 0.5, size=16, color="CDEFFF"
        )
    for sid in (1222, 1223):
        sh = shape_by_id(d.s(16), sid)
        sh.width = Inches(6.4)
        sh.height = Inches(1.9)

    # 17. Conclusion et perspectives
    d.txt(17, 942, ["CONCLUSION ET", "PERSPECTIVES"], size=60)
    place(shape_by_id(d.s(17), 942), 10.37, 1.6, 8.5, 2.1)
    d.txt(
        17,
        943,
        [
            f"▸ De −200 (aléatoire) à {ms('SARSA')} (SARSA)",
            "▸ Politique interprétable : pompage d'énergie",
            "▸ γ élevé, εmin faible, N = 12 ; SARSA plus rapide, Q-learning meilleur à 30 000 épisodes",
            "▸ Seuil −110 non atteint en moyenne",
            "",
            "Perspectives : tile coding, discrétisation adaptative, reward shaping, DQN, PPO, TD3 (version continue)",
        ],
        size=22,
    )
    place(shape_by_id(d.s(17), 943), 10.52, 3.9, 8.3, 6.0)

    # 18. Références
    s18 = d.s(18)
    d.kill(18, 1737, 1740, 1741)
    d.txt(18, 1738, "RÉFÉRENCES", size=66)
    place(shape_by_id(s18, 1738), 1.12, 1.4, 10, 1.1)
    d.txt(
        18,
        1739,
        [
            "[1] S. T. Chavali et al., « Modelling a RL Agent for Mountain Car Problem Using Q-Learning With Tabular Discretization », IEEE MysuruCon 2022, doi:10.1109/MysuruCon55714.2022.9972352",
            "[2] R. S. Sutton, A. G. Barto, Reinforcement Learning: An Introduction, 2e éd., MIT Press, 2018",
            "[3] C. J. C. H. Watkins, P. Dayan, « Q-learning », Machine Learning, 8, 279–292, 1992",
            "[4] G. Brockman et al., « OpenAI Gym », arXiv:1606.01540, 2016",
            "[5] M. Towers et al., « Gymnasium », arXiv:2407.17032, 2024 · gymnasium.farama.org (MountainCar-v0)",
            "[6] G. A. Rummery, M. Niranjan, « On-line Q-learning using connectionist systems », CUED/F-INFENG/TR 166, 1994",
            "[7] R. S. Sutton, « Generalization in RL: sparse coarse coding », NIPS 8, 1996",
            "[8] V. Mnih et al., Nature 518, 2015 (DQN) · [9] J. Schulman et al., arXiv:1707.06347, 2017 (PPO)",
            "[10] S. Fujimoto et al., ICML 2018 (TD3) · [11] W. B. Knox et al., AAAI Spring Symp., 2011 (TAMER)",
        ],
        size=18,
    )
    place(shape_by_id(s18, 1739), 1.12, 2.9, 17.6, 7.6)
    d.copy_nav(18)

    # 19. Merci
    s19 = d.s(19)
    d.kill(19, 1719, 1720, 1721, 1722, 1723)
    d.txt(19, 1718, ["MERCI", "QUESTIONS ?"], size=66)
    place(shape_by_id(s19, 1718), 11.7, 2.2, 7.5, 2.4)
    lines = [
        (1724, "Projet 3 — Machine Learning avancé"),
        (1725, "Encadrante : Setti Ghada"),
        (1726, "Code : src/ · notebooks/ · results/"),
        (1728, "Gymnasium MountainCar-v0"),
        (1727, "doi : 10.1109/MysuruCon55714.2022.9972352"),
    ]
    for k, (sid, t) in enumerate(lines):
        sh = d.txt(19, sid, "▸ " + t, size=19)
        place(sh, 11.75, 5.0 + 0.75 * k, 7.9, 0.55)
    return d


NOTES = {
    1: "Bonjour. Nous présentons le projet 3 : un agent Q-learning tabulaire pour MountainCar-v0, en reproduisant l'article de Chavali et al. (IEEE MysuruCon 2022).",
    2: "Voici les six membres de l'équipe du projet 3.",
    3: "Le plan suit trois temps : le contexte, l'approche, puis les résultats et leur discussion.",
    4: "MountainCar est un problème de récompense différée : la voiture doit reculer pour prendre de l'élan. L'état est continu, d'où la question centrale : une discrétisation tabulaire suffit-elle ? Nos objectifs : reproduire l'article et mesurer rigoureusement, sur cinq graines.",
    5: "L'article propose une grille 12 × 12 et annonce −108, proche du seuil −110. Il s'appuie sur Watkins et Sutton & Barto. Nous avons relevé plusieurs limites : score non défini, une seule exécution, décroissance non formalisée, tableau comparatif qualitatif.",
    6: "Valeurs vérifiées dans la documentation Gymnasium et par introspection : 2 variables continues, 3 actions, −1 par pas, fin au drapeau ou troncature à 200 pas. Nous distinguons bien terminated et truncated.",
    7: "Trois briques : la mise à jour TD de Bellman, la discrétisation uniforme 12 × 12, et une politique ε-greedy dont ε et α décroissent selon un schéma logarithmique contrôlé par decay — notre interprétation du « decay » de l'article.",
    8: "Le code est modulaire : environnement et agent, entraînement et évaluation, expériences et figures. Tout est testé avec pytest et paramétrable en ligne de commande.",
    9: "Le flux de données : les expériences écrivent dans results/, et figures, rapport et présentation sont régénérés uniquement à partir de ces fichiers. Aucun chiffre n'est saisi à la main.",
    10: "Avec la configuration de l'article, l'agent reste à −200 pendant ~700 épisodes, puis apprend vite et plafonne vers −165 en entraînement. Le score glouton est indiqué à droite ; le seuil −110 n'est pas atteint.",
    11: "Un facteur à la fois : α plancher 0,05 aide, un decay trop petit coupe l'exploration trop tôt, et N = 40 échoue faute de données : c'est la malédiction de la dimensionnalité.",
    12: "Synthèse des 16 configurations : SARSA est la meilleure, puis Q-learning avec α plancher 0,05. Les barres d'erreur se chevauchent souvent : il faut rester prudent.",
    13: "La politique apprise est lisible : pousser dans le sens de la vitesse. La trajectoire gloutonne montre le recul, l'oscillation puis la montée.",
    14: "Les trois chiffres à retenir : aléatoire, configuration de l'article, et meilleure configuration.",
    15: "Côté article, une seule exécution et un score non défini ; côté nous, 5 graines et une évaluation gloutonne. Nous retrouvons la tendance pour ε = 0,1 mais pas le −108.",
    16: "Les écarts s'expliquent par la définition du score, la durée d'entraînement, le schéma de décroissance et la version de l'environnement. En triplant la durée (30 000 épisodes), une graine de la configuration de l'article passe sous −110 en évaluation gloutonne : le résultat de l'article est atteignable mais pas typique. La grille uniforme montre ses limites quand N augmente.",
    17: "En conclusion, la discrétisation tabulaire suffit à apprendre une stratégie correcte, mais pas à atteindre le seuil dans notre budget. Perspectives : tile coding, reward shaping, DQN et PPO.",
    18: "Les références complètes, au format IEEE, sont dans le rapport.",
    19: "Merci de votre attention. Nous sommes prêts pour vos questions.",
}


def finalize(d: Deck) -> None:
    n = len(d.slides)
    for k, slide in enumerate(d.slides, 1):
        translate_nav(slide, d.slides)
        if k > 1:
            d.box(
                k,
                f"{k:02d} / {n:02d}",
                18.2,
                10.6,
                1.5,
                0.45,
                size=12,
                color="CDEFFF",
                anim=False,
                align=PP_ALIGN.RIGHT,
            )
        slide.notes_slide.notes_text_frame.text = NOTES[k]
        add_transition(slide)
        add_fade_animations(slide, d.anim.get(k, []))


def main() -> None:
    d = build()
    finalize(d)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    theme = d.prs.slide_master.part.part_related_by(
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme"
    )
    theme._blob = theme.blob.replace(b"Ethics of Artificial Intelligence", b"Q-Learning MountainCar")
    # Navigation du template également traduite dans les mises en page (aucune trace anglaise).
    nav_fr = {"HOME": "ACCUEIL", "ABOUT": "À PROPOS", "SERVICE": "MÉTHODE", "CONTACT": "CONTACT"}
    for layout in d.prs.slide_layouts:
        for sh in layout.shapes:
            if sh.has_text_frame:
                for para in sh.text_frame.paragraphs:
                    for run in para.runs:
                        if run.text.strip() in nav_fr:
                            run.text = nav_fr[run.text.strip()]
    d.prs.core_properties.title = "Q-Learning tabulaire sur MountainCar-v0"
    d.prs.core_properties.author = ", ".join(n for n, _ in TEAM)
    d.prs.save(str(OUT))
    print(f"PPTX écrit : {OUT} ({OUT.stat().st_size // 1024 // 1024} Mo, {len(d.slides)} diapositives)")


if __name__ == "__main__":
    main()
