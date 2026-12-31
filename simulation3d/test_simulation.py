"""Test d'intégration local, Chrome et Playwright Python (hors dépendances ML)."""
import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "screenshots"
OUT.mkdir(exist_ok=True)
data = json.loads((ROOT/"data/sim_data.json").read_text())
errors = []
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True,
                                 args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"])
    page = browser.new_page(viewport={"width":1440,"height":900},offline=True,
                            reduced_motion="reduce")
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("console",lambda msg:errors.append(msg.text) if msg.type=="error" else None)
    page.on("request",lambda req:errors.append(req.url) if req.url.startswith("http") else None)
    page.goto((ROOT/"index.html").as_uri())
    page.set_default_timeout(15000)
    print(page.title(),errors,flush=True)
    assert page.evaluate("JSON.stringify(DATA)") == page.evaluate("x=>JSON.stringify(x)",data)
    check=page.evaluate("""() => {
      const errors=[];
      for(const s of [...DATA.snapshots,...DATA.ghosts,DATA.right]){
        let x=s.start, v=0;
        s.path.forEach(([a,b,c],i)=>{
          if(Math.abs(a-Math.fround(x))>1e-7||Math.abs(b-Math.fround(v))>1e-7)
            errors.push([s.episode,i,x,a,v,b]);
          if(c!==null){
            if(s.q && Physics.greedy(s.q,[a,b])!==c) errors.push('action');
            [x,v]=Physics.step(x,v,c);
          }
        });
        if(s.reward!==1-s.path.length || s.success!==(x>=.5)) errors.push('score');
      }
      const last=DATA.snapshots.at(-1);
      if(Physics.live(last.start).reward!==last.reward)errors.push('live');
      return errors.slice(0,5);
    }""")
    print("Physique",check,flush=True)
    assert not check
    for i in range(10):
        page.keyboard.press(str((i+1)%10))
        page.evaluate("""i=>{
          const s=document.querySelector('#slider');
          s.value=[47,75,83,98,6,25,5,7,94,0][i];s.dispatchEvent(new Event('input'))
        }""",i)
        page.wait_for_timeout(350)
        assert page.locator(".active").get_attribute("data-step")==str(i), errors
        body=page.locator("#panel").inner_text()
        print(i+1,body.replace("\n"," ")[:135],page.evaluate("panel.scrollHeight-panel.clientHeight"),flush=True)
        if i==2: assert str(int(data["random"]["mean"])) in page.locator("#info").inner_text()
        if i==7: assert str(data["rewards"][-1]) in body
        if i==8: assert str(int(data["snapshots"][-1]["reward"])) in body
        if i==9: assert str(data["summary"]["REF"]["eval_mean"]).replace(".",",") in body
        page.screenshot(path=OUT/f"etape-{i+1:02}.png")
    for k in range(5):
        page.locator(f"[data-lab='{k}']").click()
        assert page.locator('tbody tr').count()>=3
    page.keyboard.press("s")
    page.evaluate("""()=>{const s=document.querySelector('#slider');
        s.value=s.max;s.dispatchEvent(new Event('input'))}""")
    assert "Drapeau atteint" in page.locator("#status").inner_text()
    page.wait_for_timeout(500)
    page.screenshot(path=OUT/"montee.png")
    for key,label in [('c','course'),('b','cerveau'),('l','direct')]:
        page.keyboard.press(key)
        page.wait_for_timeout(400)
        page.screenshot(path=OUT/f"{label}.png")
    page.locator('#speed').select_option('16')
    page.keyboard.press('r')
    page.wait_for_function("document.getElementById('status').textContent.length>0",timeout=20000)
    print("Direct",page.locator('#status').inner_text(),flush=True)
    page.set_viewport_size({"width":390,"height":844})
    page.evaluate("document.activeElement.blur()")
    for key in '1234567890':
        page.keyboard.press(key)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    browser.close()
    assert not errors,errors
    print('OK : 10 étapes, modes, physique, aucun accès réseau ni erreur console.')
