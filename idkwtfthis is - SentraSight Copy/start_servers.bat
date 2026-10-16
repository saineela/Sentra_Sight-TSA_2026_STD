@echo off
echo Starting Face Recognition Server...
start "FaceRec" python facerec.py
timeout /t 3 /nobreak >nul
echo Starting Vision Server...
start "Vision" python vision.py
timeout /t 2 /nobreak >nul
echo.
echo Servers should be running. Check if windows opened.
echo Face Rec: http://localhost:8080
echo Vision:   http://localhost:8081
echo.
pause