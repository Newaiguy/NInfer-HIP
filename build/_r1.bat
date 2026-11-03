@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
echo == true128k int4
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 > build\_R_128k.txt 2>&1
echo == 32k int4 AR
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp32km.txt --ctx 32768 --max-new 24 --kv rk4v4-e8 > build\_R_32k.txt 2>&1
echo == 32k bf16 MTP dw2
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 40 --kv bf16 --spec mtp --draft-tokens 2 > build\_R_mtp32.txt 2>&1
echo ALLDONE