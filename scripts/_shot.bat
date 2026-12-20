@echo off
rem usage: _shot.bat <output.png> <view>     e.g. _shot.bat out.png analytics
"C:\Program Files\Google\Chrome\Application\chrome.exe" --headless=new --disable-gpu --hide-scrollbars --user-data-dir=C:\Users\hello\AppData\Local\Temp\opencode\chrome_shot --window-size=1280,610 --virtual-time-budget=9000 --screenshot=%1 "http://127.0.0.1:8899/index.html?v=99&view=%2"
