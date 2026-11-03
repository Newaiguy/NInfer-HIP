@echo off
cd /d D:\ninfer-hip-migrate
cmd /c "set NINFER_PREFILL_CHUNK=1024&& D:\anaconda3\python.exe probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 4 --kv rk4v4-e8 > build\_ck_a96.txt 2>&1"
cmd /c "set NINFER_PREFILL_CHUNK=1536&& D:\anaconda3\python.exe probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 4 --kv rk4v4-e8 > build\_ck_b96.txt 2>&1"
cmd /c "set NINFER_PREFILL_CHUNK=1024&& D:\anaconda3\python.exe probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_true128k.txt --ctx 131072 --max-new 4 --kv rk4v4-e8 > build\_ck_a128.txt 2>&1"
cmd /c "set NINFER_PREFILL_CHUNK=1536&& D:\anaconda3\python.exe probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_true128k.txt --ctx 131072 --max-new 4 --kv rk4v4-e8 > build\_ck_b128.txt 2>&1"
echo ALLDONE_CK >> build\_ck.done