@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===in-process x2 task (first-touch test) @ctx131072===> build\_x2.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k_x2.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_x2.txt 2>&1
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k_x2.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_x2.txt 2>&1
echo ===alloc log @ctx131072===> build\_al.txt
set NINFER_ALLOC_LOG=1
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_al.txt 2>&1
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_al.txt 2>&1
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_al.txt 2>&1
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 >> build\_al.txt 2>&1
echo DONE_X2BAT