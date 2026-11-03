@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer

echo ===A AR 48k=== > build\_m1_A.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 >> build\_m1_A.txt 2>&1

echo ===B mtp2 simt 48k=== > build\_m1_B.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_m1_B.txt 2>&1

set NINFER_VERIFY_SIMT=0
echo ===C mtp2 prompt-route 48k=== > build\_m1_C.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_m1_C.txt 2>&1

echo ===D mtp3 prompt-route 48k=== > build\_m1_D.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 3 >> build\_m1_D.txt 2>&1

echo DONE_ALL
