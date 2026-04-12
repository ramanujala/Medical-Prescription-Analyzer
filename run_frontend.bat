@echo off
echo Starting AI Prescription Analyzer Frontend...

cd frontend

:: Install matching packages dynamically
echo Validating node modules...
call npm install

:: Start Vite React server
echo Booting React interface...
call npm run dev

pause
