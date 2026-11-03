@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
%RC% %EXE% %ART% --ids build\_CG_cp_ft_raw.txt --ctx 4096 --max-new 8 --kv bf16 > build\_S_simt_cp.txt 2>&1
set NINFER_ATTN_SIMT=0
%RC% %EXE% %ART% --ids build\_CG_cp_ft_raw.txt --ctx 4096 --max-new 8 --kv bf16 > build\_S_wmma_cp.txt 2>&1
%RC% %EXE% %ART% --ids build\_CG_fn_r_raw.txt --ctx 4096 --max-new 12 --kv bf16 > build\_S_wmma_fn.txt 2>&1
set NINFER_ATTN_SIMT=
set NINFER_DECODE_WMMA=0
%RC% %EXE% %ART% --ids build\_CG_cp_ft_raw.txt --ctx 4096 --max-new 8 --kv bf16 > build\_S_smt_cp.txt 2>&1
%RC% %EXE% %ART% --ids build\_CG_fn_r_raw.txt --ctx 4096 --max-new 12 --kv bf16 > build\_S_smt_fn.txt 2>&1
set NINFER_DECODE_WMMA=
%RC% %EXE% %ART% --ids build\_CG_fn_r_raw.txt --ctx 4096 --max-new 12 --kv bf16 > build\_S_simt_fn.txt 2>&1
echo ALLDONE