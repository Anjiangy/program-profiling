@echo off
setlocal
set "PP_ROOT=%~dp0.."
if defined PROGRAM_PROFILING_PYTHON (
  "%PROGRAM_PROFILING_PYTHON%" "%PP_ROOT%\program_profiling\cli.py" %*
  exit /b %ERRORLEVEL%
)
where python >nul 2>nul
if errorlevel 1 (
  echo program-profiling: python not found in PATH 1>&2
  exit /b 127
)
python "%PP_ROOT%\program_profiling\cli.py" %*
exit /b %ERRORLEVEL%
