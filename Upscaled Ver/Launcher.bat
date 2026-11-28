@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Hepatocatcher 2.0

rem ---------- 1. Trouver Python ----------
set "PY="
py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY python --version >nul 2>&1 && set "PY=python"
if not defined PY (
    echo [ERREUR] Python est introuvable sur cet ordinateur.
    echo.
    echo   1. Installe Python depuis https://www.python.org/downloads/
    echo   2. Pendant l'installation, COCHE la case "Add python.exe to PATH".
    echo   3. Relance ce fichier.
    echo.
    pause
    exit /b 1
)
echo Python trouve : %PY%

rem ---------- 2. Verifier les bibliotheques ----------
%PY% -c "import numpy, cv2, skimage, scipy" >nul 2>&1
if errorlevel 1 (
    echo.
    echo Installation des bibliotheques necessaires ^(une seule fois, Internet requis^)...
    %PY% -m pip install numpy opencv-python scikit-image scipy
    %PY% -c "import numpy, cv2, skimage, scipy" >nul 2>&1
    if errorlevel 1 (
        echo.
        echo [ERREUR] L'installation a echoue.
        pause
        exit /b 1
    )
)

rem ---------- 3. Verifier que le script est la ----------
if not exist "%~dp0HepatocatcherV2.py" (
    echo [ERREUR] HepatocatcherV2.py doit etre dans le meme dossier que ce fichier/must be in the same folder as file.
    pause
    exit /b 1
)

rem ---------- 4. Choisir l'image ----------
set "TARGET=%~1"
if not defined TARGET (
    echo.
    echo Glisse une image ^(ou un dossier^) dans cette fenetre, puis appuie sur Entree /Drop an image ^(or folder^) on this window then press Enter :
    set /p "TARGET="
)
set "TARGET=%TARGET:"=%"
if not defined TARGET (
    echo Aucune image choisie/No image shown.
    pause
    exit /b 1
)
if not exist "%TARGET%" (
    echo [ERREUR] Introuvable : %TARGET%
    pause
    exit /b 1
)

rem ---------- 5. Choisir le mode ----------
echo.
echo   1 = Analyser et sauvegarder les resultats / Analyze and save results
echo   2 = Mode interactif ^(curseurs, touche S pour sauvegarder, Echap pour quitter^)
choice /c 12 /n /m "Ton choix (1 ou 2) : "
if errorlevel 2 (
    %PY% "%~dp0HepatocatcherV2.py" "%TARGET%" -o "%~dp0resultats" --interactive
) else (
    echo.
    echo Analyse en cours...
    %PY% "%~dp0HepatocatcherV2.py" "%TARGET%" -o "%~dp0resultats" --show-rejected
)
if errorlevel 1 (
    echo.
    echo [ERREUR] Le script a rencontre un probleme.
    pause
    exit /b 1
)

echo.
echo Termine. Les resultats sont dans le dossier "resultats"/Done. Results are in the "resultats" folder.
if exist "%~dp0resultats" start "" "%~dp0resultats"
pause
