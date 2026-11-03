@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_DEBUG=1
set NINFER_MTP_TRACE=1
set NINFER_LOGIT_PROBE=1
set EXE=build\ninfer_mini_nordc.exe
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo === A: tiny prompt oracle ===
set NINFER_MTP_COL_BACK=1
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_tiny.txt --ctx 4096 --max-new 3 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 1 > build\_tiny_or.txt 2>&1
echo === B: t500 oracle with logit rank probe for token 7 ===
set NINFER_MTP_REF=7
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_t500.txt --ctx 4096 --max-new 3 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 1 > build\_ref7.txt 2>&1
set NINFER_MTP_REF=
set NINFER_MTP_COL_BACK=
echo DONE
