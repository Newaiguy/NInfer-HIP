@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ORACLE_LOOP=128
echo === A: ascii draft oracle ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii.txt --ctx 16384 --max-new 4 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 4 > build\_ascii_draft.txt 2>&1
echo === B: ascii target oracle ===
set NINFER_MTP_TARGET_ORACLE=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii.txt --ctx 16384 --max-new 4 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 4 > build\_ascii_target.txt 2>&1
echo DONE
