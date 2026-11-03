@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === A_AR
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --kv rk4v4-e8 --max-new 16 > build\_df_A.txt 2>&1
echo === B_DFLASH2
set NINFER_DFLASH_DIAG=1
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --kv rk4v4-e8 --max-new 16 --spec dflash2 --draft-tokens 3 > build\_df_B.txt 2>&1
echo === C_MTP2
set NINFER_DFLASH_DIAG=
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --kv rk4v4-e8 --max-new 16 --spec mtp --draft-tokens 2 > build\_df_C.txt 2>&1
echo DFLASH_AB_DONE