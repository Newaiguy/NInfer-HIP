@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == 1 base 4ke
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 10 --kv bf16 > build\_V_4ke_base.txt 2>&1
echo == 2 base 4ke again
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 10 --kv bf16 > build\_V_4ke_base2.txt 2>&1
echo == 3 SmallT-force 4ke
set NINFER_ATTN_PROMPT_WMMA=0
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 10 --kv bf16 > build\_V_4ke_st.txt 2>&1
echo == 4 SmallT-force 8km
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 10 --kv bf16 > build\_V_8km_st.txt 2>&1
echo == 5 SmallT-force 16km
%RC% %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 10 --kv bf16 > build\_V_16km_st.txt 2>&1
set NINFER_ATTN_PROMPT_WMMA=
echo == 6 DECODE_WMMA=0 4ke rerun
set NINFER_DECODE_WMMA=0
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 10 --kv bf16 > build\_V_4ke_w0b.txt 2>&1
set NINFER_DECODE_WMMA=
echo ALLDONE