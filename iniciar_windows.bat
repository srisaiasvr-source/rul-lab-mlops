@echo off
setlocal
cd /d "%~dp0"
echo ----------------------------------------------
echo RUL Lab - Iniciador local para Windows
echo ----------------------------------------------
if not exist ".venv\Scripts\python.exe" (
    echo Creando entorno virtual de Python ...
    py -3.11 -m venv .venv 2>nul
    if errorlevel 1 (
        py -3 -m venv .venv 2>nul
        if errorlevel 1 python -m venv .venv
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Instala Python 3.11 desde python.org y vuelve a intentarlo.
    pause
    exit /b 1
)
echo Instalando/verificando librerias...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR de instalacion. Revisa tu conexion o version de Python.
    pause
    exit /b 1
)
echo Iniciando sitio local: http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
pause
