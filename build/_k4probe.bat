@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_EXTRA_DEFS=-DNINFER_K4_NOALU
call build\_rebuild_g.bat ops\softmax_attention\dense\causal_cache\prompt.cu
echo BUILD_RC=%ERRORLEVEL%
copy /y build\infer_mini_nordc.exe build\infer_k4noalu.exe >nul
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===NOALU-32K===
python probe_rebuilt\run_capture.py build\infer_k4noalu.exe %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
echo ALLDONE_K4PROBE