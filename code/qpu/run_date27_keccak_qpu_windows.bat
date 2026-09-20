@echo off
setlocal
pushd "%~dp0"

set "STAGE=%~1"
if "%STAGE%"=="" set "STAGE=status"
set "SOLVER=%~2"
set "OUTPUT_DIR=outputs\DATE27_keccak_QPU_fixed_DP_PP"
set "SOLVER_ARGS="
set "CONFIRM_ARGS="

if not "%SOLVER%"=="" set "SOLVER_ARGS=--solver %SOLVER%"
if /I "%STAGE%"=="run" set "CONFIRM_ARGS=--confirm-qpu"

if /I "%STAGE%"=="self-test" goto run
if /I "%STAGE%"=="embed" goto run
if /I "%STAGE%"=="preflight" goto run
if /I "%STAGE%"=="run" goto run
if /I "%STAGE%"=="status" goto run

echo Invalid stage: %STAGE%
echo Usage: %~nx0 [self-test^|embed^|preflight^|run^|status] [solver_id]
popd
exit /b 2

:run
echo Python:
where python
python --version
if errorlevel 1 goto failed
echo Stage: %STAGE%
echo Output: %OUTPUT_DIR%
if not "%SOLVER%"=="" echo Requested solver: %SOLVER%
echo.

python run_date27_keccak_qpu_fixed_dp_pp.py ^
  --stage %STAGE% ^
  --embedding-seeds 20 ^
  --embedding-timeout 60 ^
  --annealing-time-us 100 ^
  --chain-strength-prefactor 1 ^
  --gauges 4 ^
  --reads 250 ^
  --out-dir "%OUTPUT_DIR%" ^
  %SOLVER_ARGS% %CONFIRM_ARGS%

if errorlevel 1 goto failed
echo.
echo DATE27 fixed DP/PP QPU %STAGE% stage complete.
popd
exit /b 0

:failed
echo.
echo Command failed with exit code %errorlevel%.
popd
exit /b 1
