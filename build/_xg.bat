@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG0_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_XG0.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG1_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_XG1.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG2_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_XG2.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG3_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_XG3.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG4_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_XG4.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG5_raw.txt --ctx 4096 --max-new 6 --kv bf16 > D:\ninfer-hip-migrate\build\_XG5.txt 2>&1
echo ALLDONE