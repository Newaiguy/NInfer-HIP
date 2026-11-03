@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === dw1 no window ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii32k.txt --ctx 40000 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_w32_nowin.txt 2>&1
echo === dw1 window 2048 ===
set NINFER_MTP_ATTN_WINDOW=2048
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii32k.txt --ctx 40000 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_w32_win2048.txt 2>&1
echo === dw2 window 2048 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii32k.txt --ctx 40000 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 2 > build\_w32_win2048_dw2.txt 2>&1
echo === dw3 window 2048 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii32k.txt --ctx 40000 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 3 > build\_w32_win2048_dw3.txt 2>&1
echo DONE
