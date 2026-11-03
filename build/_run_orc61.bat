@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ORACLE_LOOP=16
set NINFER_MTP_TARGET_ORACLE=1
echo ==== 61k target-oracle ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose61k.txt --ctx 131072 --max-new 4 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_orc61_target.txt 2>&1
timeout /t 25 /nobreak > nul
set NINFER_MTP_TARGET_ORACLE=
echo ==== 61k draft-oracle ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose61k.txt --ctx 131072 --max-new 4 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_orc61_draft.txt 2>&1
echo DONE
