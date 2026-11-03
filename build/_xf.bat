@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF1_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF1.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF2_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF2.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF3_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF3.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF4_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF4.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF5_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF5.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF6_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF6.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF7_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF7.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF8_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF8.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF9_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF9.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF10_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF10.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_IF11_raw.txt --ctx 4096 --max-new 32 --kv bf16 > D:\ninfer-hip-migrate\build\_XF11.txt 2>&1
echo ALLDONE