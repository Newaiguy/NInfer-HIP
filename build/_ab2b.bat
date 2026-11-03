@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EM=build\enginePRE.exe

echo ===A1 OLD ar=== > build\_ab2.txt
python probe_rebuilt\run_capture.py %EM% %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 >> build\_ab2.txt 2>&1

echo ===B1 NEW ar=== >> build\_ab2.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 >> build\_ab2.txt 2>&1

echo ===A2 OLD mtp2 pertoken=== >> build\_ab2.txt
python probe_rebuilt\run_capture.py %EM% %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_ab2.txt 2>&1

echo ===B2 NEW mtp2 batched=== >> build\_ab2.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_ab2.txt 2>&1

set NINFER_MT_BATCH=0
echo ===B3 NEW mtp2 pertoken=== >> build\_ab2.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_ab2.txt 2>&1
set NINFER_MT_BATCH=

echo ===A3 OLD ar again=== >> build\_ab2.txt
python probe_rebuilt\run_capture.py %EM% %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 >> build\_ab2.txt 2>&1
echo DONE_AB2
