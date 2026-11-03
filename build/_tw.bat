@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
set NINFER_DECODE_WMMA=0
echo ENVCHECK:
python -c "import os;print('parent DECODE_WMMA=%r'%os.environ.get('NINFER_DECODE_WMMA'))"
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 8 --kv bf16 > build\_U_4ke_w0.txt 2>&1
set NINFER_DECODE_WMMA=
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 8 --kv bf16 > build\_U_4ke_def.txt 2>&1
set NINFER_ATTN_SIMT=0
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 8 --kv bf16 > build\_U_4ke_nosimt.txt 2>&1
set NINFER_ATTN_SIMT=
echo ALLDONE