@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_end400.txt --ctx 8192 --max-new 24 --kv bf16 > build\_E400.txt 2>&1
echo E400_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_end900.txt --ctx 8192 --max-new 24 --kv bf16 > build\_E900.txt 2>&1
echo E900_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_end1300.txt --ctx 8192 --max-new 24 --kv bf16 > build\_E1300.txt 2>&1
echo E1300_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_end2000.txt --ctx 8192 --max-new 24 --kv bf16 > build\_E2000.txt 2>&1
echo E2000_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_end4000.txt --ctx 8192 --max-new 24 --kv bf16 > build\_E4000.txt 2>&1
echo E4000_DONE
echo ALLDONE