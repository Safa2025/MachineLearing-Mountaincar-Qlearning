"""Outils de manipulation du template PPTX (texte, images, ordre, transitions, animations)."""

from __future__ import annotations

import copy

from lxml import etree
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
NAV = {
    "HOME": "ACCUEIL",
    "ABOUT": "À PROPOS",
    "SERVICE": "MÉTHODE",
    "CONTACT": "CONTACT",
    "LOGO": "ESPRIT · ML",
}


def shape_by_text(slide, text: str):
    """Première forme dont le texte commence par `text` (insensible à la casse)."""
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().upper().startswith(text.upper()):
            return sh
    raise KeyError(text)


def shape_by_id(slide, sid: int):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    raise KeyError(sid)


def set_text(
    shape, lines, size: float | None = None, bold: bool | None = None, bullet: str | None = None
) -> None:
    """Remplace le texte en conservant la mise en forme du premier run/paragraphe."""
    if isinstance(lines, str):
        lines = [lines]
    tf = shape.text_frame
    p0 = tf.paragraphs[0]
    rpr = None
    r0 = p0._p.find(qn("a:r"))
    if r0 is not None and r0.find(qn("a:rPr")) is not None:
        rpr = copy.deepcopy(r0.find(qn("a:rPr")))
    ppr = copy.deepcopy(p0._p.find(qn("a:pPr"))) if p0._p.find(qn("a:pPr")) is not None else None
    txbody = tf._txBody
    for p in list(txbody.findall(qn("a:p"))):
        txbody.remove(p)
    for line in lines:
        p = etree.SubElement(txbody, qn("a:p"))
        if ppr is not None:
            p.append(copy.deepcopy(ppr))
        r = etree.SubElement(p, qn("a:r"))
        if rpr is not None:
            r.append(copy.deepcopy(rpr))
        t = etree.SubElement(r, qn("a:t"))
        t.text = (bullet + line) if bullet else line
    for para in tf.paragraphs:
        for run in para.runs:
            if size:
                run.font.size = Pt(size)
            if bold is not None:
                run.font.bold = bold


def place(shape, left, top, width=None, height=None) -> None:
    shape.left, shape.top = Inches(left), Inches(top)
    if width is not None:
        shape.width = Inches(width)
    if height is not None:
        shape.height = Inches(height)


def delete(shape) -> None:
    shape._element.getparent().remove(shape._element)


def add_picture_fit(slide, path: str, left, top, width, height):
    """Ajoute une image centrée dans la boîte (rapport d'aspect conservé)."""
    from PIL import Image

    w, h = Image.open(path).size
    scale = min(width / w, height / h)
    pw, ph = w * scale, h * scale
    return slide.shapes.add_picture(
        path, Inches(left + (width - pw) / 2), Inches(top + (height - ph) / 2), Inches(pw), Inches(ph)
    )


def translate_nav(slide, prs_slides) -> None:
    """Traduit la barre de navigation et ajoute les liens internes."""
    targets = {"HOME": 0, "ABOUT": 1, "SERVICE": 6, "CONTACT": len(prs_slides) - 1}
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        key = sh.text_frame.text.strip()
        if key in NAV:
            tf = sh.text_frame
            tf.word_wrap = False
            tf.paragraphs[0].runs[0].text = NAV[key]
            for r in tf.paragraphs[0].runs[1:]:
                r.text = ""
            if key in targets:
                sh.click_action.target_slide = prs_slides[targets[key]]
            if key != "LOGO":
                sh.left = sh.left - Inches(0.25)


def reorder(prs, order: list[int]) -> None:
    """Conserve et ordonne les diapositives d'indices `order` (0-indexés) ; supprime les autres."""
    sld_lst = prs.slides._sldIdLst
    ids = list(sld_lst)
    keep = [ids[i] for i in order]
    for el in ids:
        if el not in keep:
            prs.part.drop_rel(el.get(qn("r:id")))
        sld_lst.remove(el)
    for el in keep:
        sld_lst.append(el)


def add_transition(slide) -> None:
    """Transition « fondu » sobre."""
    sld = slide._element
    for old in sld.findall(qn("p:transition")):
        sld.remove(old)
    tr = etree.fromstring(f'<p:transition xmlns:p="{P_NS}" spd="med"><p:fade/></p:transition>')
    timing = sld.find(qn("p:timing"))
    if timing is not None:
        timing.addprevious(tr)
    else:
        ext = sld.find(qn("p:extLst"))
        (ext.addprevious(tr) if ext is not None else sld.append(tr))


def add_fade_animations(slide, shape_ids: list[int]) -> None:
    """Animations d'apparition (fondu) enchaînées automatiquement « après le précédent »."""
    if not shape_ids:
        return
    sld = slide._element
    for old in sld.findall(qn("p:timing")):
        sld.remove(old)
    nid = [3]

    def n():
        nid[0] += 1
        return nid[0]

    pars = []
    for k, sid in enumerate(shape_ids):
        delay = "0"
        a, b, c, d = n(), n(), n(), n()
        pars.append(f'''<p:par><p:cTn id="{a}" fill="hold"><p:stCondLst><p:cond delay="{delay if k == 0 else 0}"/></p:stCondLst><p:childTnLst>
<p:par><p:cTn id="{b}" presetID="10" presetClass="entr" presetSubtype="0" fill="hold" nodeType="{"afterEffect" if k else "afterEffect"}">
<p:stCondLst><p:cond delay="{0 if k == 0 else 150}"/></p:stCondLst><p:childTnLst>
<p:set><p:cBhvr><p:cTn id="{c}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{sid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>
<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{d}" dur="500"/><p:tgtEl><p:spTgt spid="{sid}"/></p:tgtEl></p:cBhvr></p:animEffect>
</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>''')
    xml = f'''<p:timing xmlns:p="{P_NS}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>
<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>
<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>
{"".join(pars)}
</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn>
<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>
<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>
</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'''
    el = etree.fromstring(xml)
    ext = sld.find(qn("p:extLst"))
    (ext.addprevious(el) if ext is not None else sld.append(el))


def add_textbox(
    slide,
    text_lines,
    left,
    top,
    width,
    height,
    size=18,
    color="FFFFFF",
    font="Montserrat",
    bold=False,
    align=None,
):
    from pptx.dml.color import RGBColor

    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    if isinstance(text_lines, str):
        text_lines = [text_lines]
    for k, line in enumerate(text_lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        if align:
            p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.name, r.font.bold = Pt(size), font, bold
        r.font.color.rgb = RGBColor.from_string(color)
    return tb


__all__ = ["Emu"]
