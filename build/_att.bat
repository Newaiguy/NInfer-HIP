@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===A5_48k_base===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_cp64kL.txt --ctx 65536 --max-new 8 --kv rk4v4-e8
echo ===A4_48k_skipattn===
set "NINFER_SKIP_ATTN_SIMT=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_cp64kL.txt --ctx 65536 --max-new 8 --kv rk4v4-e8
set "NINFER_SKIP_ATTN_SIMT="
echo ===A2_126k_group6===
set "NINFER_SIMT_GROUP=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_true128kL.txt --ctx 131072 --max-new 8 --kv rk4v4-e8
set "NINFER_SIMT_GROUP="
echo ===A3_126k_splits16===
set "NINFER_SIMT_SPLITS=16"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_true128kL.txt --ctx 131072 --max-new 8 --kv rk4v4-e8
set "NINFER_SIMT_SPLITS="
echo ===DONE===
