@echo off
setlocal
pushd "%~dp0"

set "STAGE=%~1"
if "%STAGE%"=="" set "STAGE=build"
set "BUILD_JOBS=%~2"
if "%BUILD_JOBS%"=="" set "BUILD_JOBS=0"
set "EMBED_JOBS=%~3"
if "%EMBED_JOBS%"=="" set "EMBED_JOBS=0"
set "OUTPUT_DIR=outputs\DATE27_keccak_main"
set "CONFIG_FILE=%OUTPUT_DIR%\date27_keccak_config.json"
set "RUN_MODE=--overwrite"

if /I "%STAGE%"=="self-test" goto self_test
if /I "%STAGE%"=="build" goto choose_build_mode
if /I "%STAGE%"=="hardware" goto choose_hardware_mode
if /I "%STAGE%"=="all" goto choose_all_mode

echo Invalid stage: %STAGE%
echo Usage: %~nx0 [build^|hardware^|all^|self-test] [build_jobs] [embedding_jobs]
popd
exit /b 2

:choose_build_mode
if exist "%CONFIG_FILE%" set "RUN_MODE=--resume"
goto run_experiment

:choose_hardware_mode
if not exist "%CONFIG_FILE%" (
  echo Hardware stage requires an existing build in %OUTPUT_DIR%.
  popd
  exit /b 2
)
set "RUN_MODE=--resume"
goto run_experiment

:choose_all_mode
if exist "%CONFIG_FILE%" set "RUN_MODE=--resume"
goto run_experiment

:self_test
echo Python:
where python
python --version
if errorlevel 1 goto failed
python -c "import neal, dimod, dwave_networkx, minorminer; print('imports OK')"
if errorlevel 1 goto failed
python run_date27_keccak_experiment.py --self-test
if errorlevel 1 goto failed
echo Self-test complete.
popd
exit /b 0

:run_experiment
echo Python:
where python
python --version
if errorlevel 1 goto failed
echo.
echo Stage: %STAGE%
echo Logical build workers: %BUILD_JOBS%
echo Embedding workers: %EMBED_JOBS%
echo Output: %OUTPUT_DIR%
echo.

python run_date27_keccak_experiment.py ^
  --stage %STAGE% ^
  --lane-widths 1,2,4,8,16,32,64 ^
  --rounds full ^
  --target-seeds 0:4 ^
  --topologies pegasus zephyr ^
  --embedding-seeds 10 ^
  --embedding-timeout 60 ^
  --reads 500 ^
  --sweeps 5000 ^
  --chain-strengths 0.5,1,2 ^
  --build-jobs %BUILD_JOBS% ^
  --jobs %EMBED_JOBS% ^
  --no-logical-sa ^
  --no-embedded-sa ^
  --formulations DB DP PB PP ^
  --out-dir "%OUTPUT_DIR%" ^
  %RUN_MODE%

if errorlevel 1 goto failed
echo.
echo DATE27 Keccak %STAGE% stage complete.
popd
exit /b 0

:failed
echo.
echo Command failed with exit code %errorlevel%.
popd
exit /b 1
