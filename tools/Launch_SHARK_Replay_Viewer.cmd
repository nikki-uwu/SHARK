@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
set "SERVER_PY=%SCRIPT_DIR%shark_replay_viewer.py"

if not exist "%SERVER_PY%" (
    echo [ERROR] Could not find "%SERVER_PY%"
    pause
    exit /b 1
)

set "PY_EXE="

rem Prefer Windows base Anaconda, then active Conda env, standard installs, and PATH (python / py)
if exist "C:\Users\manok\anaconda3\python.exe" set "PY_EXE=C:\Users\manok\anaconda3\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\anaconda3\python.exe" set "PY_EXE=%USERPROFILE%\anaconda3\python.exe"
if not defined PY_EXE if defined CONDA_PREFIX (
    if exist "%CONDA_PREFIX%\python.exe" set "PY_EXE=%CONDA_PREFIX%\python.exe"
)
if not defined PY_EXE if exist "%USERPROFILE%\miniconda3\python.exe" set "PY_EXE=%USERPROFILE%\miniconda3\python.exe"
if not defined PY_EXE if exist "%LOCALAPPDATA%\miniconda3\python.exe" set "PY_EXE=%LOCALAPPDATA%\miniconda3\python.exe"
if not defined PY_EXE if exist "C:\ProgramData\anaconda3\python.exe" set "PY_EXE=C:\ProgramData\anaconda3\python.exe"

rem Fallback: search PATH for a real python.exe (skip WindowsApps Store stub), then py launcher
if not defined PY_EXE (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        echo "%%P" | findstr /I "WindowsApps" >nul
        if errorlevel 1 (
            if not defined PY_EXE set "PY_EXE=%%P"
        )
    )
)
if not defined PY_EXE (
    for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do (
        if not defined PY_EXE set "PY_EXE=%%P"
    )
)

if not defined PY_EXE (
    echo [ERROR] Could not find a valid Python installation with NumPy.
    echo Checked C:\Users\manok\anaconda3, %USERPROFILE%\anaconda3, CONDA_PREFIX, miniconda3, and PATH ^(python / py^).
    pause
    exit /b 1
)

rem Set JAVA_HOME to sibling SlimeVR-Server JDK 17 if unset and present
if not defined JAVA_HOME (
    for %%I in ("%SCRIPT_DIR%..\..\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2") do (
        if exist "%%~fI\bin\java.exe" set "JAVA_HOME=%%~fI"
    )
)
if not defined JAVA_HOME (
    for %%I in ("%SCRIPT_DIR%..\.tooling\jdk17") do (
        if exist "%%~fI\bin\java.exe" set "JAVA_HOME=%%~fI"
    )
)

rem Keep BLAS/OpenMP/Torch single-threaded per worker process
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "TORCH_NUM_THREADS=1"

echo [SHARK Viewer] Launching with: "%PY_EXE%"
if defined JAVA_HOME echo [SHARK Viewer] JAVA_HOME: "%JAVA_HOME%"
echo [SHARK Viewer] Close the browser tab or click "Quit App" to stop cleanly.
echo.

"%PY_EXE%" "%SERVER_PY%" %*
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
    echo.
    echo [SHARK Viewer] Exited with code %RC%.
    pause
)
exit /b %RC%
