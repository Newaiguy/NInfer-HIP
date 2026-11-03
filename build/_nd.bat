@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_nd_30k_f05.txt --ctx 40960 --max-new 12 --kv rk4v4-e8 > build\_ND30.txt 2>&1
echo ND30_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_nd_60k_f05.txt --ctx 73728 --max-new 12 --kv rk4v4-e8 > build\_ND60.txt 2>&1
echo ND60_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_nd_90k_f05.txt --ctx 102400 --max-new 12 --kv rk4v4-e8 > build\_ND90.txt 2>&1
echo ND90_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_nd_120k_f05.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 > build\_ND120.txt 2>&1
echo ND120_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_nd_120k_f50.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 > build\_ND120m.txt 2>&1
echo ALLDONE