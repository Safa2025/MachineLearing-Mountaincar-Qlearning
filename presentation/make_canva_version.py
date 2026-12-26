"""Produit une version allégée de la présentation, plus facile à importer dans Canva.

Les images PNG opaques de plus de 300 Ko sont redimensionnées (1600 px maximum)
et réduites à 256 couleurs ; les images transparentes sont seulement redimensionnées.
Le contenu, les animations, les transitions et les notes restent inchangés.

Usage : python presentation/make_canva_version.py
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE / "Presentation_Projet3_QLearning_MountainCar.pptx"
DST = HERE / "Presentation_Projet3_QLearning_MountainCar_Canva.pptx"
SEUIL = 300_000


def alleger_png(data: bytes) -> bytes:
    """Retourne une version plus légère d'une image PNG, ou l'original si le gain est nul."""
    im = Image.open(io.BytesIO(data))
    im.thumbnail((1600, 1600))
    if im.mode == "RGBA" and im.getextrema()[3][0] == 255:
        im = im.convert("RGB")
    if im.mode == "RGB":
        im = im.quantize(256, method=Image.Quantize.MEDIANCUT)
    out = io.BytesIO()
    im.save(out, "PNG", optimize=True)
    return out.getvalue() if len(out.getvalue()) < len(data) else data


def main() -> None:
    """Copie le PPTX en allégeant les images volumineuses."""
    with zipfile.ZipFile(SRC) as zin, zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if (
                info.filename.startswith("ppt/media/")
                and info.filename.endswith(".png")
                and len(data) > SEUIL
            ):
                data = alleger_png(data)
            zout.writestr(info.filename, data)
    print(f"PPTX allégé : {DST} ({DST.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
