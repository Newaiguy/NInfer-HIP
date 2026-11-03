@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "ROCM_PATH=C:\Program Files\AMD\ROCm\7.2"
set "PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%"
D:\ninfer-hip-migrate\lucebox-eval\server\build-win\luce_server.exe "S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf" --target-device hip:0 --max-ctx 4096 --host 127.0.0.1 --port 18081 > D:\ninfer-hip-migrate\build\luce_ctrl_out.txt 2>&1
echo EXIT=%ERRORLEVEL%
