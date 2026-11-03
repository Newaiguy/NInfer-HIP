@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG_cp_ft_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C0_cp_ft.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG_cp_fr_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C0_cp_fr.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG_fn_t_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C0_fn_t.txt 2>&1
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG_fn_r_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C0_fn_r.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG_cp_ft_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C1_cp_ft.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG_cp_fr_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C1_cp_fr.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG_fn_t_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C1_fn_t.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_CG_fn_r_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C1_fn_r.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_OG0_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C1o_cp_ft.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_OG0_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C1o_cp_fr.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_OG0_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C1o_fn_t.txt 2>&1
SET NINFER_DECODE_WMMA=0&& python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --ids D:\ninfer-hip-migrate\build\_OG0_raw.txt --ctx 4096 --max-new 8 --kv bf16 > D:\ninfer-hip-migrate\build\_C1o_fn_r.txt 2>&1
echo ALLDONE