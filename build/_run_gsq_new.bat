@echo off
set PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%
set NINFER_GDN_CHUNKED=
"D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe" "E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer" "Hello" --ctx 512 --max-new 8 --no-graph 2>&1
echo EXIT=%ERRORLEVEL%
