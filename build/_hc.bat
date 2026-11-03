@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===same binary, high capacities today===> build\_hc.txt
echo --- hc_ctx81920 --- >> build\_hc.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 16 --kv rk4v4-e8 >> build\_hc.txt 2>&1
echo --- hc_ctx81920 --- >> build\_hc.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 16 --kv rk4v4-e8 >> build\_hc.txt 2>&1
echo --- hc_ctx98304 --- >> build\_hc.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8 >> build\_hc.txt 2>&1
echo --- hc_ctx131072 --- >> build\_hc.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 >> build\_hc.txt 2>&1
echo DONE_HC