@echo off
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===ABCD round1 old6===
python probe_rebuilt\run_capture.py build\old6.exe %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===ABCD round1 gold===
python probe_rebuilt\run_capture.py build\probe_gb.exe %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===ABCD round2 gold===
python probe_rebuilt\run_capture.py build\probe_gb.exe %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===ABCD round2 old6===
python probe_rebuilt\run_capture.py build\old6.exe %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo DONE_ABCD