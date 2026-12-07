@echo off
setlocal
pushd "%~dp0"

set "STAGE=%~1"
if "%STAGE%"=="" set "STAGE=embedding"
set "EMBED_JOBS=%~2"
if "%EMBED_JOBS%"=="" set "EMBED_JOBS=2"
set "LOGICAL_CSV=%~3"
if "%LOGICAL_CSV%"=="" set "LOGICAL_CSV=..\..\data\classic\raw\new_runs\keccak_main\keccak_logical.csv"
set "OUTPUT_DIR=..\..\data\classic\raw\new_runs\keccak_Z12"
set "CONFIG_FILE=%OUTPUT_DIR%\keccak_z12_config.json"
set "RUN_MODE=--overwrite"

if /I "%STAGE%"=="self-test" goto self_test
if /I "%STAGE%"=="embedding" goto choose_mode
if /I "%STAGE%"=="frontier-sa" goto choose_mode
if /I "%STAGE%"=="all" goto choose_mode

echo Invalid stage: %STAGE%
echo Usage: %~nx0 [embedding^|frontier-sa^|all^|self-test] [embedding_jobs] [logical_csv]
popd
exit /b 2

:choose_mode
if exist "%CONFIG_FILE%" set "RUN_MODE=--resume"
if not exist "%LOGICAL_CSV%" (
  echo Logical CSV was not found:
  echo   %LOGICAL_CSV%
  echo.
  echo Pass it as the third argument, for example:
  echo   %~nx0 embedding 2 "..\..\data\classic\raw\uniform\Z16_P16\keccak_logical.csv"
  popd
  exit /b 2
)
goto run_experiment

:self_test
echo Python:
where python
python --version
if errorlevel 1 goto failed
python -c "import neal, dimod, dwave_networkx, minorminer; print('imports OK')"
if errorlevel 1 goto failed
python run_z12_ideal.py --self-test
if errorlevel 1 goto failed
echo Z12 self-test complete.
popd
exit /b 0

:run_experiment
echo Python:
where python
python --version
if errorlevel 1 goto failed
echo.
echo Stage: %STAGE%
echo Embedding workers: %EMBED_JOBS%
echo Logical source: %LOGICAL_CSV%
echo Output: %OUTPUT_DIR%
echo.

python run_z12_ideal.py ^
  --stage %STAGE% ^
  --logical-csv "%LOGICAL_CSV%" ^
  --lane-widths 4,8,16,32,64 ^
  --rounds full ^
  --target-seeds 0:4 ^
  --embedding-seeds 10 ^
  --embedding-timeout 60 ^
  --frontier-conditions 4:7,8:4,16:2,32:1,64:1 ^
  --reads 500 ^
  --sweeps 5000 ^
  --chain-strengths 0.5,1,2 ^
  --jobs %EMBED_JOBS% ^
  --no-logical-sa ^
  --no-embedded-sa ^
  --out-dir "%OUTPUT_DIR%" ^
  %RUN_MODE%

if errorlevel 1 goto failed
echo.
echo ideal-Z12 %STAGE% stage complete.
popd
exit /b 0

:failed
echo.
echo Command failed with exit code %errorlevel%.
popd
exit /b 1
