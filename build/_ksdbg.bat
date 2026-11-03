@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_KSPLIT_DBG
call D:\ninfer-hip-migrate\build\_rebuild_g.bat ops\attn_input_proj\q8\q8_dflash2_attn_input.cu
set NINFER_EXTRA_DEFS=
set PYTHONIOENCODING=utf-8
set NINFER_DFLASH_PROPDBG=1
D:\anaconda3\python.exe probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\infer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --kv rk4v4-e8 --max-new 6 --spec dflash2 --draft-tokens 3 --no-graph --lm-head-draft > build\_ksdbg.txt 2>&1
echo DONE_KSDBG