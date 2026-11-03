@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===ledger across the cliff===> build\_cl2.txt
echo --- cl_ctx57344 --- >> build\_cl2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 57344 --max-new 4 --kv rk4v4-e8 >> build\_cl2.txt 2>&1
echo --- cl_ctx65536 --- >> build\_cl2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 4 --kv rk4v4-e8 >> build\_cl2.txt 2>&1
echo DONE_CL2