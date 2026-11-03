@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 7391. Remember it. What is the secret verification code? Answer with digits only." --ctx 2048 --max-new 24 --kv bf16 > build\_N0.txt 2>&1
echo N0_7391_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 48213. Remember it. What is the secret verification code? Answer with digits only." --ctx 2048 --max-new 24 --kv bf16 > build\_N1.txt 2>&1
echo N1_48213_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 4821. Remember it. What is the secret verification code? Answer with digits only." --ctx 2048 --max-new 24 --kv bf16 > build\_N2.txt 2>&1
echo N2_4821_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 8213. Remember it. What is the secret verification code? Answer with digits only." --ctx 2048 --max-new 24 --kv bf16 > build\_N3.txt 2>&1
echo N3_8213_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 12345. Remember it. What is the secret verification code? Answer with digits only." --ctx 2048 --max-new 24 --kv bf16 > build\_N4.txt 2>&1
echo N4_12345_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 98765. Remember it. What is the secret verification code? Answer with digits only." --ctx 2048 --max-new 24 --kv bf16 > build\_N5.txt 2>&1
echo N5_98765_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 22222. Remember it. What is the secret verification code? Answer with digits only." --ctx 2048 --max-new 24 --kv bf16 > build\_N6.txt 2>&1
echo N6_22222_DONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% "The secret verification code is 31415. Remember it. What is the secret verification code? Answer with digits only." --ctx 2048 --max-new 24 --kv bf16 > build\_N7.txt 2>&1
echo N7_31415_DONE
echo ALLDONE