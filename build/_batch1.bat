@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_p1k.txt --ctx 32768 --max-new 1 --kv bf16 --no-graph > build\_pf_bf16.txt 2>&1
echo BF16DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_p1k.txt --ctx 32768 --max-new 1 --kv rk4v4-e8 --no-graph > build\_pf_i4.txt 2>&1
echo I4DONE
set NINFER_PROFILE_PREFILL=
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_32k_i4_mtp1.txt 2>&1
echo MTPDONE
