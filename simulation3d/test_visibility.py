"""Vérifie la présence effective de la carrosserie, y compris sans WebGL."""
from pathlib import Path
from io import BytesIO
from PIL import Image
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parent
with sync_playwright() as pw:
    for gpu in [False,True]:
        browser = pw.chromium.launch(channel="chrome",headless=True,
            args=["--enable-unsafe-swiftshader","--use-angle=swiftshader"] if gpu
            else ["--disable-webgl","--disable-gpu"])
        page = browser.new_page(offline=True,viewport={"width":1366,"height":768})
        errors=[]
        page.on("pageerror",lambda err:errors.append(str(err)))
        for _ in range(4):
            page.goto((root/"index.html").as_uri())
            page.reload()
            page.wait_for_function("()=>Number(document.querySelector('#slider').value)>1",timeout=6000)
            assert not errors,errors
        page.wait_for_selector(".vehicle")
        if not gpu:
            assert not page.evaluate("!!document.createElement('canvas').getContext('webgl2')")
        page.keyboard.press("g")
        if gpu:
            page.wait_for_selector("#world canvas:not(#sky)")
            assert not page.locator('#road').is_visible()
            page.keyboard.press("g")
        else:
            assert page.locator("#renderer").is_disabled()
        page.keyboard.press("s")
        page.wait_for_function("()=>Number(document.querySelector('#slider').value)>15",polling=100,timeout=10000)
        start=page.locator(".vehicle").first.bounding_box()
        page.wait_for_function("()=>Number(document.querySelector('#slider').value)>65",polling=100,timeout=15000)
        page.keyboard.press("Space")
        box=page.locator(".vehicle").first.bounding_box()
        assert abs(box["x"]-start["x"])>50
        png=page.screenshot(path=root/"screenshots"/("retour-3D.png" if gpu else "sans-WebGL.png"))
        crop=Image.open(BytesIO(png)).convert("RGB").crop((box["x"],box["y"],box["x"]+box["width"],box["y"]+box["height"]))
        yellow=sum(1 for r,g,b in crop.getdata() if r>220 and g>155 and b<100)
        assert yellow>250, yellow
        page.locator("#speed").select_option("4")
        page.locator("#play").click()
        page.wait_for_function("()=>document.getElementById('status').textContent.includes('Drapeau atteint')",polling=50,timeout=25000)
        assert not errors,errors
        print("WebGL:",gpu,"yellow pixels:",yellow,"arrival OK",flush=True)
        browser.close()
