import zipfile, io, re
from PIL import Image
src='presentation/Presentation_Projet3_QLearning_MountainCar.pptx'
dst='presentation/Presentation_Projet3_QLearning_MountainCar_Canva.pptx'
zi=zipfile.ZipFile(src)
names=zi.namelist()
rels=' '.join(zi.read(n).decode('utf8','ignore') for n in names if n.endswith('.rels'))
used={m for m in re.findall(r'media/([\w.]+)',rels)}
zo=zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED)
drop=0
for n in names:
    b=zi.read(n)
    if n.startswith('ppt/media/'):
        if n.split('/')[-1] not in used: drop+=1; continue
        if n.endswith('.png') and len(b)>300_000:
            im=Image.open(io.BytesIO(b)); im.thumbnail((1600,1600))
            if im.mode=='RGBA' and im.getextrema()[3][0]==255: im=im.convert('RGB')
            if im.mode=='RGB': im=im.quantize(256, method=Image.Quantize.MEDIANCUT)
            o=io.BytesIO(); im.save(o,'PNG',optimize=True); b=o.getvalue() if len(o.getvalue())<len(b) else b
    zo.writestr(zi.getinfo(n) if not n.startswith('ppt/media/') else n,b)
zo.close(); import os; print('médias inutilisés retirés:',drop,'taille:',round(os.path.getsize(dst)/1e6,1),'Mo')