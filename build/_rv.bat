@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===repeatability 3x per ctx, graph ON===> build\_rv.txt
echo --- ctx49152 r1 --- >> build\_rv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 >> build\_rv.txt 2>&1
echo --- ctx49152 r2 --- >> build\_rv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 >> build\_rv.txt 2>&1
echo --- ctx81920 r1 --- >> build\_rv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 16 --kv rk4v4-e8 >> build\_rv.txt 2>&1
echo --- ctx81920 r2 --- >> build\_rv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 16 --kv rk4v4-e8 >> build\_rv.txt 2>&1
echo --- ctx81920 r1 --- >> build\_rv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 16 --kv rk4v4-e8 >> build\_rv.txt 2>&1
echo --- ctx81920 r2 --- >> build\_rv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 16 --kv rk4v4-e8 >> build\_rv.txt 2>&1
echo --- ctx49152 r1 --- >> build\_rv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 >> build\_rv.txt 2>&1
echo --- ctx49152 r2 --- >> build\_rv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 >> build\_rv.txt 2>&1
echo DONE_RV