@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===budget threshold sweep (dummy after engine)===> build\_bg.txt
set NINFER_DUMMY_MB=0
echo --- bg_mb0 --- >> build\_bg.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_bg.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_DUMMY_MB=96
echo --- bg_mb96 --- >> build\_bg.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_bg.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_DUMMY_MB=160
echo --- bg_mb160 --- >> build\_bg.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_bg.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_DUMMY_MB=224
echo --- bg_mb224 --- >> build\_bg.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_bg.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_DUMMY_MB=288
echo --- bg_mb288 --- >> build\_bg.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_bg.txt 2>&1
set NINFER_DUMMY_MB=
set NINFER_DUMMY_MB=384
echo --- bg_mb384 --- >> build\_bg.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_bg.txt 2>&1
set NINFER_DUMMY_MB=
echo DONE_BG