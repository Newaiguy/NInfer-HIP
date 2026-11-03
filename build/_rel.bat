@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===A_529===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8  --max-new 12 --tasks tasks_t500.txt --ctx 4096
echo ===B_8K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8  --max-new 12 --tasks tasks_cp8km.txt --ctx 16384
echo ===C_32K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8  --max-new 12 --tasks tasks_long.txt --ctx 32768
echo ===D_48K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8  --max-new 12 --tasks tasks_cp64km.txt --ctx 65536
echo ===E_64K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8  --max-new 12 --tasks tasks_fw64k.txt --ctx 131072
echo ===F_96K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8  --max-new 12 --tasks tasks_fw96k.txt --ctx 131072
echo ===G_126K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8  --max-new 12 --tasks tasks_true128k.txt --ctx 131072
echo ===H_MTP_3K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --spec mtp --draft-tokens 2 --max-new 96 --tasks tasks_t3kL.txt --ctx 8192
echo ===I_MTP_32K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --spec mtp --draft-tokens 2 --max-new 96 --tasks tasks_cp32kL.txt --ctx 49152
echo ALLDONE_REL