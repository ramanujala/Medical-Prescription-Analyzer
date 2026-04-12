@echo off
echo Starting AI Prescription Analyzer Backend...

cd backend

:: Create virtual environment if it doesn't exist
if not exist "venv" (
    echo Creating Python virtual environment...
    python -m venv venv
)

:: Activate the virtual environment
call venv\Scripts\activate

:: Install required packages
echo Checking and installing dependencies...
pip install -r requirements.txt

:: Start the FastAPI server
echo Starting the FastAPI server on port 8000...
uvicorn main:app --reload

pause
