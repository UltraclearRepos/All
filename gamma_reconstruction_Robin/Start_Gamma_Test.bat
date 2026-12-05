@echo off
REM ============================================================
REM  Gamma-Einheit OHNE Ultraschall testen (nur Schaetzer)
REM
REM  Startet gamma_test.py: Teensy -> MAP-Schaetzer
REM  -> Live-Fenster + Protokoll. Kein usfusion, kein UDP.
REM  Diese Datei liegt im Ordner "estimator" neben gamma_test.py;
REM  der Ordner ist eigenstaendig und kann kopiert werden.
REM ============================================================

REM ---------------- Einstellungen (hier anpassen) ----------------
set "PY=py"
set "COM_PORT=COM4"
set "WINDOW_S=10.0"
set "ACTIVITY_BQ=30000"
set "CAL_FILE=cal\cal_32mm_20261119.json"
set "REPLAY_FILE=Messdaten\live_estimations_20260916.csv"
REM Aktivitaets-Prior: leer lassen (set "ACTIVITY_BQ=") = ohne A-Prior schaetzen
REM Zusaetzliche Optionen fuer den Schaetzer, an alle Aufrufe angehaengt. Beispiele:
REM   --z-prior none          z-Prior aus        --z-prior 40 0.8   anderer z-Prior
REM   --activity-sigma 1.0    breiterer A-Prior  --no-fov-prior     Arbeitsvolumen-Prior aus
REM   --q-static 0            adaptives Tracking aus   --q-pos 10   Tracking-Bewegung
REM   --exclude D1            Diode ausschliessen
REM   --no-tracking           ohne Tracking      --likelihood quasi Likelihood
set "EXTRA_ARGS=--z-prior 40 0.5 --q-static 0 --no-tracking"
REM ---------------------------------------------------------------

setlocal DisableDelayedExpansion
set "ACT_ARG=--activity %ACTIVITY_BQ%"
if "%ACTIVITY_BQ%"=="" set "ACT_ARG="
pushd "%~dp0" 2>nul
if errorlevel 1 goto no_folder
if not exist "gamma_test.py" goto no_script
if not exist "%CAL_FILE%" goto no_cal
%PY% -c "import numpy, scipy, serial, matplotlib" >nul 2>&1
if errorlevel 1 goto no_packages

:menu
cls
echo ============================================================
echo   Gamma-Einheit testen - ohne Ultraschall
echo ============================================================
echo.
echo   Kalibrierung : %CAL_FILE%
echo   Teensy-Port  : %COM_PORT%     Fenster: %WINDOW_S% s
echo   Aktivitaet   : %ACTIVITY_BQ% Bq
echo   Extra-Optionen: %EXTRA_ARGS%
echo.
echo   1  Live-Test, Quellposition unbekannt
echo   2  Live-Test mit bekannter Quellposition - Fehler wird berechnet
echo   3  Test ohne Hardware: aufgezeichnete Daten abspielen
echo   Q  Beenden
echo.
echo   Protokoll, Rohdaten und Abschlussbild: testlogs
echo   Im Live-Fenster: Taste r setzt Tracker und Statistik zurueck.
echo.
choice /c 123Q /n /m "Auswahl: "
if errorlevel 4 goto done
if errorlevel 3 goto replay
if errorlevel 2 goto live_true
if errorlevel 1 goto live
goto menu

:live
%PY% "gamma_test.py" --cal "%CAL_FILE%" --port %COM_PORT% --window %WINDOW_S% %ACT_ARG% --log auto --record auto --save-plot auto %EXTRA_ARGS%
goto after

:live_true
echo.
echo   Quellposition im Detektor-Koordinatensystem in mm, z = Abstand zur Diodenebene.
set "TX="
set "TY="
set "TZ="
set /p "TX=  x [mm]: "
set /p "TY=  y [mm]: "
set /p "TZ=  z [mm]: "
if not defined TX goto menu
if not defined TY goto menu
if not defined TZ goto menu
%PY% "gamma_test.py" --cal "%CAL_FILE%" --port %COM_PORT% --window %WINDOW_S% %ACT_ARG% --true %TX% %TY% %TZ% --log auto --record auto --save-plot auto %EXTRA_ARGS%
goto after

:replay
%PY% "gamma_test.py" --cal "%CAL_FILE%" --replay "%REPLAY_FILE%" --window 1.0 %ACT_ARG% --log auto --save-plot auto %EXTRA_ARGS%
goto after

:after
echo.
pause
goto menu

:no_folder
echo   Ordner nicht erreichbar: "%~dp0"
goto fail
:no_script
echo   "gamma_test.py" fehlt neben dieser Datei.
goto fail
:no_cal
echo   Kalibrierdatei "%CAL_FILE%" fehlt.
goto fail
:no_packages
echo   Python-Pakete fehlen. Einmalig installieren:
echo     %PY% -m pip install numpy scipy pyserial matplotlib
goto fail
:fail
echo.
pause
popd
exit /b 1

:done
popd
exit /b 0
