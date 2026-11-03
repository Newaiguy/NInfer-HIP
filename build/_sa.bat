@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===attn skip at 48k frontier===> build\_sa.txt
set NINFER_SKIP_ATTN_SIMT=1
echo --- A_stage_81920_skipattn --- >> build\_sa.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 81920 --max-new 8 --kv rk4v4-e8 >> build\_sa.txt 2>&1
set NINFER_SKIP_ATTN_SIMT=
set NINFER_SKIP_ATTN_SIMT=1
echo --- B_stage_49152_skipattn --- >> build\_sa.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 8 --kv rk4v4-e8 >> build\_sa.txt 2>&1
set NINFER_SKIP_ATTN_SIMT=
echo DONE_SA