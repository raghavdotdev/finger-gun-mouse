@echo off
setlocal
cd /d "%~dp0"
set "ENVNAME="
if exist env_name.txt set /p ENVNAME=<env_name.txt
if not defined ENVNAME goto nosetup
if not exist "%~dp0%ENVNAME%\Scripts\python.exe" goto nosetup
if not exist gesture_mouse.py goto nofiles
"%~dp0%ENVNAME%\Scripts\python.exe" gesture_mouse.py %*
pause
exit /b 0

:nosetup
echo The packages are not installed yet. Double click setup.bat first.
pause
exit /b 1

:nofiles
echo gesture_mouse.py is missing from this folder.
pause
exit /b 1
