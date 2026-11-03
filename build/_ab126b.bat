@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===SANITY_ctx2048===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_t500.txt --ctx 4096 --max-new 32 --kv rk4v4-e8
echo ===D_skipATTN_126k===
set "NINFER_SKIP_ATTN_SIMT=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_true128kL.txt --ctx 131072 --max-new 20 --kv rk4v4-e8
set "NINFER_SKIP_ATTN_SIMT="
echo ===DONE===
