@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===ablation 2x4 across cliff===> build\_ab.txt
echo --- ab_57344_base --- >> build\_ab.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 57344 --max-new 16 --kv rk4v4-e8 >> build\_ab.txt 2>&1
set NINFER_SKIP_MLP=1
echo --- ab_57344_skipMLP --- >> build\_ab.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 57344 --max-new 16 --kv rk4v4-e8 >> build\_ab.txt 2>&1
set NINFER_SKIP_MLP=
set NINFER_SKIP_ATTN_SIMT=
set NINFER_SKIP_ATTN_SIMT=1
echo --- ab_57344_skipATTN --- >> build\_ab.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 57344 --max-new 16 --kv rk4v4-e8 >> build\_ab.txt 2>&1
set NINFER_SKIP_MLP=
set NINFER_SKIP_ATTN_SIMT=
set NINFER_SKIP_MLP=1& set NINFER_SKIP_ATTN_SIMT=1
echo --- ab_57344_skipBOTH --- >> build\_ab.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 57344 --max-new 16 --kv rk4v4-e8 >> build\_ab.txt 2>&1
set NINFER_SKIP_MLP=
set NINFER_SKIP_ATTN_SIMT=
echo --- ab_65536_base --- >> build\_ab.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_ab.txt 2>&1
set NINFER_SKIP_MLP=1
echo --- ab_65536_skipMLP --- >> build\_ab.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_ab.txt 2>&1
set NINFER_SKIP_MLP=
set NINFER_SKIP_ATTN_SIMT=
set NINFER_SKIP_ATTN_SIMT=1
echo --- ab_65536_skipATTN --- >> build\_ab.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_ab.txt 2>&1
set NINFER_SKIP_MLP=
set NINFER_SKIP_ATTN_SIMT=
set NINFER_SKIP_MLP=1& set NINFER_SKIP_ATTN_SIMT=1
echo --- ab_65536_skipBOTH --- >> build\_ab.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 >> build\_ab.txt 2>&1
set NINFER_SKIP_MLP=
set NINFER_SKIP_ATTN_SIMT=
echo DONE_AB