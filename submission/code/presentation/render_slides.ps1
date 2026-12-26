param([string]$pptx, [string]$out)
New-Item -ItemType Directory -Force $out | Out-Null
$pp = New-Object -ComObject PowerPoint.Application
$d = $pp.Presentations.Open((Resolve-Path $pptx).Path, $true, $false, $false)
foreach ($i in 1..$d.Slides.Count) { $d.Slides.Item($i).Export("$((Resolve-Path $out).Path)\s$i.png", "PNG", 1280, 720) }
$d.Close(); $pp.Quit()
