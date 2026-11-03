@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ORACLE_LOOP=16
set NINFER_MTP_TARGET_ORACLE=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 4 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_oracle128k_target.txt 2>&1
set NINFER_MTP_TARGET_ORACLE=
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 4 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_oracle128k_draft.txt 2>&1
echo DONE
