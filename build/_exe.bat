@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===P0_occ_ctx4096===
set "NINFER_ATTN_OCC=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 8 --kv rk4v4-e8
set "NINFER_ATTN_OCC="
echo ===P1_old_exe_128k===
python probe_rebuilt\run_capture.py build\infer_mini.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_true128kL.txt --ctx 131072 --max-new 8 --kv rk4v4-e8
echo ===P2_new_exe_128k===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_true128kL.txt --ctx 131072 --max-new 8 --kv rk4v4-e8
echo ===DONE===
