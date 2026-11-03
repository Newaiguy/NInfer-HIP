@echo off
setlocal
set PKGROOT=D:\Qwen3-27B-Deploy-migrate\kvmem-rocm-beta2\kvmem-rocm-windows
set BIN=%PKGROOT%\bin
set SERVER=%BIN%\llama-kvmem-server.exe
set UIDIR=%PKGROOT%\share\kvmem\ui
set PORT=18200
set NGL=99
set CTX=262144
set BATCH=1024
set GSQ=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
set MMPROJ=S:\NLP_Qwen\mmproj-Qwen3.8-27B-BF16.gguf
set LOGFILE=D:\ninfer-hip-migrate\build\_kvmem_srv.log
set ROCBLAS_USE_HIPBLASLT=0
set HIP_VISIBLE_DEVICES=0
set PATH=%BIN%;%PATH%
"%SERVER%" -m "%GSQ%" --mmproj "%MMPROJ%" --no-mmproj-offload --device ROCm0 -ngl %NGL% --load-mode none --host 127.0.0.1 --port %PORT% --webui --ui-dir "%UIDIR%" -c %CTX% -b %BATCH% -n 16384 --kvmem --kvmem-budget 32768 --kvmem-gen-reserve 32768 --kvmem-block-tokens 128 --kvmem-query-policy user -ctk q8_0 -ctv q4_0 --spec-type draft-mtp --spec-draft-n-max 2 --spec-kv-dtype f16 --kvmem-mtp-state replay --image-max-tokens 512 --enable-thinking --reasoning-budget 4096 > "%LOGFILE%" 2>&1
echo SERVEREXIT
