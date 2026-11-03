@echo off
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===8K===
python probe_rebuilt\run_capture.py build\H13.exe %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===96K===
python probe_rebuilt\run_capture.py build\H13.exe %ART% --tasks tasks_fw96k.txt --ctx 131072 --max-new 8 --kv rk4v4-e8
echo ===MTP===
python probe_rebuilt\run_capture.py build\H13.exe %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 63 --kv rk4v4-e8 --spec mtp --draft-tokens 2
echo H13_DONE
