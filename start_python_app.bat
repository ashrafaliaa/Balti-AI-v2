@echo off
cd /d "%~dp0"
echo Installing/Verifying Dependencies...
pip install flask flask-cors google-generativeai sounddevice numpy scipy python-dotenv

echo Starting Balti Voice AI (Flask Web Server)...


python main.py
pause
