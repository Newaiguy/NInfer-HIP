@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_TRACE=1
echo === ar ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii32k.txt --ctx 40000 --max-new 32 --kv rk4v4-e8 > build\_a32_ar.txt 2>&1
echo === dw1 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii32k.txt --ctx 40000 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_a32_dw1.txt 2>&1
echo === dw2 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii32k.txt --ctx 40000 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 2 > build\_a32_dw2.txt 2>&1
echo DONE
