@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===capacity discriminator=== > build\_cd.txt
echo --- A: ctx131072 4Kprompt AR --- >> build\_cd.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> build\_cd.txt 2>&1
echo --- B: ctx8192 4Kprompt AR --- >> build\_cd.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 8192 --max-new 12 --kv rk4v4-e8 >> build\_cd.txt 2>&1
echo --- C: ctx131072 4Kprompt AR splits32 --- >> build\_cd.txt
set NINFER_SIMT_SPLITS=32
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> build\_cd.txt 2>&1
echo --- D: ctx131072 48Kprompt AR splits32 --- >> build\_cd.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 8 --kv rk4v4-e8 >> build\_cd.txt 2>&1
echo DONE_CD
