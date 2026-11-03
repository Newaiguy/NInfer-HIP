@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===capacity sweep with SHORT frontier (4K)===> build\_cd2.txt
echo --- ctx8192 t3k --- >> build\_cd2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 8192 --max-new 12 --kv rk4v4-e8 >> build\_cd2.txt 2>&1
echo --- ctx49152 t3k --- >> build\_cd2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 >> build\_cd2.txt 2>&1
echo --- ctx98304 t3k --- >> build\_cd2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 98304 --max-new 12 --kv rk4v4-e8 >> build\_cd2.txt 2>&1
echo --- ctx131072 t3k --- >> build\_cd2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> build\_cd2.txt 2>&1
echo DONE_CD2
