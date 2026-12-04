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

rem Prefer the MKL + numba shark_py Conda env, then active Conda env and standard Anaconda / Miniconda installs
if exist "C:\Users\manok\anaconda3\envs\shark_py\python.exe" set "PY_EXE=C:\Users\manok\anaconda3\envs\shark_py\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\anaconda3\envs\shark_py\python.exe" set "PY_EXE=%USERPROFILE%\anaconda3\envs\shark_py\python.exe"
if not defined PY_EXE if defined CONDA_PREFIX (
    if exist "%CONDA_PREFIX%\python.exe" set "PY_EXE=%CONDA_PREFIX%\python.exe"
)
if not defined PY_EXE if exist "C:\Users\manok\anaconda3\python.exe" set "PY_EXE=C:\Users\manok\anaconda3\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\anaconda3\python.exe" set "PY_EXE=%USERPROFILE%\anaconda3\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\miniconda3\python.exe" set "PY_EXE=%USERPROFILE%\miniconda3\python.exe"
if not defined PY_EXE if exist "%LOCALAPPDATA%\miniconda3\python.exe" set "PY_EXE=%LOCALAPPDATA%\miniconda3\python.exe"
if not defined PY_EXE if exist "C:\ProgramData\anaconda3\python.exe" set "PY_EXE=C:\ProgramData\anaconda3\python.exe"

rem Fallback: search PATH for a real python.exe (skip WindowsApps Store stub)
if not defined PY_EXE (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        echo "%%P" | findstr /I "WindowsApps" >nul
        if errorlevel 1 (
            if not defined PY_EXE set "PY_EXE=%%P"
        )
    )
)

if not defined PY_EXE (
    echo [ERROR] Could not find a valid Python installation with NumPy.
    echo Checked shark_py Conda env, CONDA_PREFIX, %USERPROFILE%\anaconda3, miniconda3, and PATH.
    pause
    exit /b 1
)

rem Keep BLAS/OpenMP/Numba/Torch single-threaded per worker process
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMBA_NUM_THREADS=1"
set "TORCH_NUM_THREADS=1"

echo [SHARK Viewer] Launching with: "%PY_EXE%"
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
