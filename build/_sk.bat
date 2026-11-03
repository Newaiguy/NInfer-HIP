@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===skip ablation t3k===> build\_sk.txt
echo --- A49152_base --- >> build\_sk.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 >> build\_sk.txt 2>&1
echo --- B81920_base --- >> build\_sk.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 12 --kv rk4v4-e8 >> build\_sk.txt 2>&1
set NINFER_SKIP_MLP=1
echo --- C81920_skipmlp --- >> build\_sk.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 12 --kv rk4v4-e8 >> build\_sk.txt 2>&1
set NINFER_SKIP_MLP=
set NINFER_SKIP_GDN=1
echo --- D81920_skipgdn --- >> build\_sk.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 12 --kv rk4v4-e8 >> build\_sk.txt 2>&1
set NINFER_SKIP_GDN=
set NINFER_SKIP_ATTN_SIMT=1
echo --- E81920_skipattn --- >> build\_sk.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 12 --kv rk4v4-e8 >> build\_sk.txt 2>&1
set NINFER_SKIP_ATTN_SIMT=
set NINFER_SKIP_ATTN_SIMT=1
echo --- F49152_skipattn --- >> build\_sk.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 >> build\_sk.txt 2>&1
set NINFER_SKIP_ATTN_SIMT=
echo DONE_SK