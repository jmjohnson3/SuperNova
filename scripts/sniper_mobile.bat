@echo off
cd /d C:\Users\josh\Git\SuperNovaBets
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
netstat -ano | findstr /c:":8518 " | findstr LISTENING >nul && exit /b 0
.venv\Scripts\python.exe -B -m sports_sniper.mobile.app --notify >> logs\sniper_mobile.log 2>&1
