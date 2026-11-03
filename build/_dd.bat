@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_d0.txt --ctx 8192 --max-new 16 --kv bf16 > build\_D0.txt 2>&1
echo D0_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_d5.txt --ctx 8192 --max-new 16 --kv bf16 > build\_D5.txt 2>&1
echo D5_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_d15.txt --ctx 8192 --max-new 16 --kv bf16 > build\_D15.txt 2>&1
echo D15_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_d30.txt --ctx 8192 --max-new 16 --kv bf16 > build\_D30.txt 2>&1
echo D30_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_d45.txt --ctx 8192 --max-new 16 --kv bf16 > build\_D45.txt 2>&1
echo D45_DONE
echo ALLDONE