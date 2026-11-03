@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
echo === v529 ar ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 > build\_V1_ar.txt 2>&1
echo === v529 dw2 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --spec mtp --draft-tokens 2 > build\_V1_d2.txt 2>&1
echo === v32k dw2 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 48 --kv bf16 --spec mtp --draft-tokens 2 > build\_V1_32.txt 2>&1
echo ALLDONE