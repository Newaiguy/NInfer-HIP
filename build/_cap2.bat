@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ---- A: 48K frontier, ctx65536, probe ----
set NINFER_SKIP_ATTN_SIMT=3
echo ===A48ref===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp64kL.txt --ctx 65536 --max-new 8 --kv rk4v4-e8
echo ---- B: 48K frontier, ctx131072, probe ----
echo ===B48big===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp64kL.txt --ctx 131072 --max-new 8 --kv rk4v4-e8
echo ---- C: 126K frontier, ctx131072, probe ----
echo ===C126===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_true128kL.txt --ctx 131072 --max-new 8 --kv rk4v4-e8
echo ---- D: 48K frontier, ctx131072, neutral partials ----
set NINFER_SKIP_ATTN_SIMT=1
echo ===D48bigskip===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp64kL.txt --ctx 131072 --max-new 8 --kv rk4v4-e8
echo ===DONE===
