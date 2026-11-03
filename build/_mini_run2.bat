@echo off
set "PATH=%PATH%;C:\Program Files\AMD\ROCm\7.2\bin"
"D:\ninfer-hip-migrate\build\infer_mini_nordc.exe" "E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer" --chat --ctx 16384 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --max-new 8
