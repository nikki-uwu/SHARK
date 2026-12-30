@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul && (
  python -c "import numpy, scipy" >nul 2>nul && (
    python -B "%~dp0serve_viewer.py" --open
    goto :done
  )
)
where py >nul 2>nul && (
  py -3 -c "import numpy, scipy" >nul 2>nul && (
    py -3 -B "%~dp0serve_viewer.py" --open
    goto :done
  )
)
if exist "%USERPROFILE%\anaconda3\python.exe" (
  "%USERPROFILE%\anaconda3\python.exe" -B "%~dp0serve_viewer.py" --open
  goto :done
)
echo Could not find Python 3 with numpy and scipy. Install Python 3 or add it to PATH.
pause
exit /b 1
:done
if errorlevel 1 pause
