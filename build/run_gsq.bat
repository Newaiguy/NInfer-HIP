@echo off
set PATH=C:\Program Files\AMD\ROCm.2in;%PATH%
"D:
infer-hip-migrateuild
infer_mini_nordc.exe" "E:
infer-models\qwen3_8_27b_gsq_iq3s.ninfer" "Hello" --ctx 512 --max-new 8 --no-graph
echo EXIT=%ERRORLEVEL%
