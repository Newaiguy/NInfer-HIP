@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv int8 > build\_R_i8_g1.txt 2>&1
echo . done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv int8 > build\_R_i8_g2.txt 2>&1
echo . done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv int8 > build\_R_i8_g3.txt 2>&1
echo . done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv int8 > build\_R_i8_g4.txt 2>&1
echo . done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv int8 > build\_R_i8_g5.txt 2>&1
echo . done
set NINFER_DECODE_WMMA=0
echo . done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv int8 > build\_R_i8_nw1.txt 2>&1
echo . done
set NINFER_DECODE_WMMA=0
echo . done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv int8 > build\_R_i8_nw2.txt 2>&1
echo . done
set NINFER_DECODE_WMMA=0
echo . done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv int8 > build\_R_i8_nw3.txt 2>&1
echo . done
set NINFER_DECODE_WMMA=0
echo . done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv int8 > build\_R_i8_nw4.txt 2>&1
echo . done
set NINFER_DECODE_WMMA=0
echo . done
python probe_rebuilt\run_capture.py build\engineA.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 6 --kv int8 > build\_R_i8_nw5.txt 2>&1
echo . done
echo ALLDONE