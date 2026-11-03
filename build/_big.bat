@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 32768 --max-new 32 --kv bf16 > build\_B32a.txt 2>&1
echo B32a_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 32768 --max-new 32 --kv bf16 --spec mtp --draft-tokens 1 > build\_B32m.txt 2>&1
echo B32m_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_128k.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 > build\_K128a.txt 2>&1
echo K128a_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_128k.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_K128m.txt 2>&1
echo ALLDONE