import os, subprocess, time
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUT = r"C:\Users\hello\Downloads\CryoGuard\outputs\dashboard"
UD = r"C:\Users\hello\AppData\Local\Temp\opencode\chrome_shot"
views = ["overview", "map", "lake", "slope", "review", "analytics", "data", "reports", "settings"]
import time
stamp = str(int(time.time()))
for v in views:
    png = os.path.join(OUT, "_v_%s.png" % v)
    if os.path.exists(png):
        os.remove(png)
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
           "--user-data-dir=" + UD, "--window-size=1280,610", "--virtual-time-budget=7000",
           "--screenshot=" + png, "http://127.0.0.1:8899/index.html?v=" + stamp + "#" + v]
    subprocess.run(cmd, capture_output=True, timeout=120)
    ok = os.path.exists(png)
    print("%-10s %s %s" % (v, "OK " if ok else "FAIL", os.path.getsize(png) if ok else 0))
