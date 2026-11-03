@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===K1 12K AR new exe=== > build\_env12k.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 16 --kv rk4v4-e8 >> build\_env12k.txt 2>&1
echo ===K2 micobench=== >> build\_env12k.txt
build_nordc\bench_gemv_wall.exe 2>&1 >> build\_env12k.txt
build_nordc\bench_vec_wall.exe 2>&1 >> build\_env12k.txt
echo DONE_ENV
