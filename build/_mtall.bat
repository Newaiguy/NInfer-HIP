@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
echo === _S_ar ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16  > build\_S_ar.txt 2>&1
echo === _S_d1 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --spec mtp --draft-tokens 1 > build\_S_d1.txt 2>&1
echo === _S_d2 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --spec mtp --draft-tokens 2 > build\_S_d2.txt 2>&1
echo === _S_d3 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 48 --kv bf16 --spec mtp --draft-tokens 3 > build\_S_d3.txt 2>&1
echo === _W8_ar ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 10240 --max-new 16 --kv bf16  > build\_W8_ar.txt 2>&1
echo === _W8_d2 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 10240 --max-new 16 --kv bf16 --spec mtp --draft-tokens 2 > build\_W8_d2.txt 2>&1
echo === _W12_ar ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv bf16  > build\_W12_ar.txt 2>&1
echo === _W12_d2 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv bf16 --spec mtp --draft-tokens 2 > build\_W12_d2.txt 2>&1
echo ALLDONE