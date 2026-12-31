"""Capture facultative de la scène seule. Requiert Playwright, Chrome et ffmpeg."""
from pathlib import Path
import base64
import subprocess
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parent
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True,
                                 args=["--enable-unsafe-swiftshader"])
    page = browser.new_page(viewport={"width":1280,"height":720},offline=True)
    # Avancer l'horloge de rendu à pas fixe, indépendamment du débit de capture.
    page.add_init_script("""window.requestAnimationFrame = fn => {window.tick=fn;return 1}""")
    page.goto((root/"index.html").as_uri())
    page.add_style_tag(content="header,footer{display:none}body,main{display:block;height:100vh}")
    page.evaluate("""async()=>{
      await new Promise(resolve=>new ResizeObserver((_,r)=>{r.disconnect();resolve()}).observe(world));
      window.out=document.createElement('canvas');out.width=1280;out.height=720;
      window.ctx=out.getContext('2d');
      window.clock=performance.now()+500;
      document.getElementById('renderer').click();
      tick(clock);
      document.getElementById('ascent').click();
      window.capture=(i)=>{
        tick(clock+i*1000/30);
        ctx.drawImage(document.getElementById('sky'),0,0);
        ctx.drawImage(document.querySelector('#world canvas:last-of-type'),0,0);
        return out.toDataURL('image/jpeg',.95).split(',')[1];
      }
    }""")
    n=page.evaluate("DATA.snapshots.at(-1).path.length-1")
    encoder=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y",
        "-f","image2pipe","-framerate","30","-vcodec","mjpeg","-i","-",
        "-c:v","libx264","-preset","veryfast","-crf","17","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(root/"MountainCar-Montee.mp4")],stdin=subprocess.PIPE)
    for frame in range(n*2+45):
        raw=page.evaluate("i=>capture(i)",frame)
        encoder.stdin.write(base64.b64decode(raw))
        if frame%90==0:
            print(frame,page.locator("#hud").inner_text(),flush=True)
    encoder.stdin.close()
    assert encoder.wait()==0
    assert "Drapeau atteint" in page.locator("#status").inner_text()
    browser.close()
