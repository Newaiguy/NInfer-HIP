@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set NINFER_PROFILE_DECODE=1
set NINFER_PROFILE_MIXER=1
echo === pf_mtp ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --spec mtp --draft-tokens 2 --no-graph > build\_PF_mtp.txt 2>&1
echo === pf_ar ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --no-graph > build\_PF_ar.txt 2>&1
echo ALLDONE