@echo off
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ATTN_WINDOW=0
cd /d D:\ninfer-hip-migrate
echo ==== 86pct ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k_86.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_a128k86_dw1.txt 2>&1
echo ==== 72pct ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k_72.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_a128k72_dw1.txt 2>&1
echo DONE
