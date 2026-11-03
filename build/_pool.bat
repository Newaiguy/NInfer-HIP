@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set "NINFER_STEP_T=1"
set "NINFER_ALLOC_LOG=1"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===P_A_ctx131072_bwoff===
set "NINFER_ALLOC_BW=0"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_cp64kL.txt --ctx 131072
echo ===P_B_ctx131072_bwon===
set "NINFER_ALLOC_BW=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_cp64kL.txt --ctx 131072
echo ===P_C_ctx65536_bwon===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_cp64kL.txt --ctx 65536
echo ===P_D_ctx98304_bwon===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_cp64kL.txt --ctx 98304
echo ===P_E_ctx81920_bwon===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_cp64kL.txt --ctx 81920
echo ===P_F_ctx131072_bwon_nozero===
set "NINFER_KV_ZERO_INIT=0"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_cp64kL.txt --ctx 131072
echo ALLDONE_POOL