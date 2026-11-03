@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set F=D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_simt.cuh
set R4=D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r4\src\infer\src\ops\softmax_attention\dense\causal_cache\decode_t1_simt.cuh
if not exist "%F%.bak_r6src" copy "%F%" "%F%.bak_r6src" > nul
copy /y "%R4%" "%F%" > nul
echo copied %~z0
call build\_rebuild_g.bat ops\softmax_attention\dense\causal_cache\decode_t1_wmma_launch.cu
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo DONE_R4SIMT