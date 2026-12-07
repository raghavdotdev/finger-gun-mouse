@echo off
setlocal
cd /d "%~dp0"
echo === Gesture Mouse setup ===
echo Folder: %CD%
if not exist gesture_mouse.py (
  echo gesture_mouse.py is missing from this folder.
  goto fail
)
call :findpy
if not defined PY (
  echo Python 3.10 to 3.12 was not found. Trying to install Python 3.12 automatically...
  py install 3.12
  call :findpy
)
if not defined PY (
  echo.
  echo Could not find or install Python 3.12.
  echo Download "Windows installer ^(64-bit^)" for Python 3.12 from python.org/downloads,
  echo tick "Add python.exe to PATH", install, then run setup.bat again.
  goto fail
)
echo Using: %PY%

set "ENVNAME=gesture_env"
if exist "%ENVNAME%" attrib -r "%ENVNAME%\*" /s /d >nul 2>nul
if exist "%ENVNAME%" rmdir /s /q "%ENVNAME%" >nul 2>nul
if exist "%ENVNAME%" set "ENVNAME=gesture_env_%RANDOM%"
echo Creating environment: %CD%\%ENVNAME%
%PY% -m venv "%ENVNAME%"
if errorlevel 1 goto fail
"%ENVNAME%\Scripts\python.exe" -m pip --version
if errorlevel 1 goto fail
"%ENVNAME%\Scripts\python.exe" -m pip install --upgrade pip
echo Installing packages. This can take a few minutes...
"%ENVNAME%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail

echo Downloading the hand model into this folder...
if not exist hand_landmarker.task "%ENVNAME%\Scripts\python.exe" -c "import urllib.request as u; u.urlretrieve('https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task','hand_landmarker.task')" || echo Model download skipped. It will download on first run.

echo Checking the install...
"%ENVNAME%\Scripts\python.exe" -c "import cv2, mediapipe, numpy, tkinter; print('Everything imported correctly.')"
if errorlevel 1 goto fail
>"%~dp0env_name.txt" echo %ENVNAME%
echo.
echo Setup finished. Double click run.bat to start.
pause
exit /b 0

:findpy
set PY=
for %%V in (3.12 3.11 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>nul && set PY=py -%%V
  )
)
exit /b 0

:fail
echo.
echo Setup did NOT finish. Read the messages above. Common causes:
echo   - "No matching distribution found for mediapipe": use Python 3.12.
echo   - Python not found: install Python 3.12 from python.org.
echo   - "Access is denied": pause OneDrive, close other windows, then run setup.bat again.
pause
exit /b 1
