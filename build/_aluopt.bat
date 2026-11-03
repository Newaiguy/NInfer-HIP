@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
call build\_rebuild_g.bat ops\softmax_attention\dense\causal_cache\prompt.cu
echo BUILD_RC=%ERRORLEVEL%
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===ALUOPT-32K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
echo ===ALUOPT-64K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_fw64k.txt --ctx 65536 --max-new 2 --kv rk4v4-e8
echo ===ALUOPT-8K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 8 --kv rk4v4-e8
echo ALLDONE_ALUOPT