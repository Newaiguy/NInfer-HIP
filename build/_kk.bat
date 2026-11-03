@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_rec1.txt --ctx 4096 --max-new 12 --kv bf16 > build\_K1.txt 2>&1
echo K1_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_rec5.txt --ctx 4096 --max-new 12 --kv bf16 > build\_K5.txt 2>&1
echo K5_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_rec10.txt --ctx 4096 --max-new 12 --kv bf16 > build\_K10.txt 2>&1
echo K10_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_rec15.txt --ctx 4096 --max-new 12 --kv bf16 > build\_K15.txt 2>&1
echo K15_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_rec20.txt --ctx 4096 --max-new 12 --kv bf16 > build\_K20.txt 2>&1
echo K20_DONE
echo ALLDONE