@echo off
cd /d D:\ninfer-hip-migrate
call D:\ninfer-hip-migrate\build\_rebuild_g.bat ops\linear_topk\ternary.cu
call D:\ninfer-hip-migrate\build\_rebuild_g.bat models\qwen3_5\execution\draft.cpp
set PYTHONIOENCODING=utf-8
set NINFER_DFLASH_PROPDBG=1
set NINFER_LTK_RDBG=1
D:\anaconda3\python.exe probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --kv rk4v4-e8 --max-new 8 --spec dflash2 --draft-tokens 3 --no-graph --lm-head-draft > build\_dfpb7.txt 2>&1
echo DONE_DFPB7