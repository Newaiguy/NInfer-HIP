@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===short-frontier capacity scan===> build\_cs.txt
echo --- cs_ctx49152 r1 --- >> build\_cs.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 >> build\_cs.txt 2>&1
echo --- cs_ctx49152 r2 --- >> build\_cs.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 >> build\_cs.txt 2>&1
echo --- cs_ctx57344 r1 --- >> build\_cs.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 57344 --max-new 16 --kv rk4v4-e8 >> build\_cs.txt 2>&1
echo --- cs_ctx57344 r2 --- >> build\_cs.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 57344 --max-new 16 --kv rk4v4-e8 >> build\_cs.txt 2>&1
echo --- cs_ctx65536 r1 --- >> build\_cs.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_cs.txt 2>&1
echo --- cs_ctx65536 r2 --- >> build\_cs.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_cs.txt 2>&1
echo --- cs_ctx73728 r1 --- >> build\_cs.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 73728 --max-new 16 --kv rk4v4-e8 >> build\_cs.txt 2>&1
echo --- cs_ctx73728 r2 --- >> build\_cs.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 73728 --max-new 16 --kv rk4v4-e8 >> build\_cs.txt 2>&1
echo --- cs_ctx81920 r1 --- >> build\_cs.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 16 --kv rk4v4-e8 >> build\_cs.txt 2>&1
echo --- cs_ctx81920 r2 --- >> build\_cs.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 16 --kv rk4v4-e8 >> build\_cs.txt 2>&1
echo DONE_CS