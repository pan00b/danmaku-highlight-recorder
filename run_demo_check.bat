@echo off
cd /d %~dp0

set "PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"

"%PYTHON%" generate_sample_data.py
if errorlevel 1 goto :error

"%PYTHON%" main.py
if errorlevel 1 goto :error

"%PYTHON%" validate_project.py
if errorlevel 1 goto :error

echo.
echo All project checks passed.
pause
exit /b 0

:error
echo.
echo Project validation failed. Review the message above.
pause
exit /b 1
