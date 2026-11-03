@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_t500.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 > build\_P1.txt 2>&1
echo P1_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_prose30k.txt --ctx 40960 --max-new 24 --kv rk4v4-e8 > build\_P2.txt 2>&1
echo P2_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_prose61k.txt --ctx 73728 --max-new 24 --kv rk4v4-e8 > build\_P3.txt 2>&1
echo P3_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_prose91k.txt --ctx 102400 --max-new 24 --kv rk4v4-e8 > build\_P4.txt 2>&1
echo ALLDONE