@echo off
call "E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%"
"D:\ninfer-hip-migrate\lucebox-eval\server\build-win\luce_server.exe" "S:\NLP◊‘»ª”Ô—‘\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf" --target-device hip:0 --max-ctx 8192 --cache-type-k q8_0 --cache-type-v q8_0 --host 127.0.0.1 --port 18080