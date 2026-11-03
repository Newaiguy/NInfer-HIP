@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===J_529_clean===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 48 --tasks tasks_zh_small.txt --ctx 2048
echo ===K_64K_ctx64===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 12 --tasks tasks_fw64k.txt --ctx 65536
echo ===L_48K_ctx48===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 12 --tasks tasks_cp64km.txt --ctx 49152
echo ALLDONE_REL2