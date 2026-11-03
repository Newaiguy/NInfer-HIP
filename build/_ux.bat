@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_UGA_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_UXA.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_UGB_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_UXB.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_UGC_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_UXC.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_UGD_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_UXD.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_UGE_raw.txt --ctx 4096 --max-new 40 --kv bf16 > D:\ninfer-hip-migrate\build\_UXE.txt 2>&1
echo ALLDONE