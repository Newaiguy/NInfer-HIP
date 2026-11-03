@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === 128k AR ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 > build\_w128_ar.txt 2>&1
echo === 128k dw1 window ===
set NINFER_MTP_ATTN_WINDOW=2048
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_w128_dw1win.txt 2>&1
echo === 128k dw1 no window ===
set NINFER_MTP_ATTN_WINDOW=
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_w128_dw1nowin.txt 2>&1
echo DONE
