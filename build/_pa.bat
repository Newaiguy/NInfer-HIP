@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===prealloc placement test===> build\_pa.txt
set NINFER_PREALLOC_MB=147
echo --- pa_ctx57344_mb147 --- >> build\_pa.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 57344 --max-new 16 --kv rk4v4-e8 >> build\_pa.txt 2>&1
set NINFER_PREALLOC_MB=
set NINFER_PREALLOC_MB=147
echo --- pa_ctx57344_mb147 --- >> build\_pa.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 57344 --max-new 16 --kv rk4v4-e8 >> build\_pa.txt 2>&1
set NINFER_PREALLOC_MB=
set NINFER_PREALLOC_MB=0
echo --- pa_ctx65536_mb0 --- >> build\_pa.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_pa.txt 2>&1
set NINFER_PREALLOC_MB=
set NINFER_PREALLOC_MB=64
echo --- pa_ctx65536_mb64 --- >> build\_pa.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_pa.txt 2>&1
set NINFER_PREALLOC_MB=
set NINFER_PREALLOC_MB=129
echo --- pa_ctx65536_mb129 --- >> build\_pa.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_pa.txt 2>&1
set NINFER_PREALLOC_MB=
set NINFER_PREALLOC_MB=263
echo --- pa_ctx65536_mb263 --- >> build\_pa.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_pa.txt 2>&1
set NINFER_PREALLOC_MB=
set NINFER_PREALLOC_MB=0
echo --- pa_ctx81920_mb0 --- >> build\_pa.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 16 --kv rk4v4-e8 >> build\_pa.txt 2>&1
set NINFER_PREALLOC_MB=
echo DONE_PA