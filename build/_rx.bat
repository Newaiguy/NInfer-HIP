@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_RG0_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_RX0.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_RG2_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_RX2.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_RG4_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_RX4.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_RG8_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_RX8.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_RG16_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_RX16.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_RG24_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_RX24.txt 2>&1
echo ALLDONE