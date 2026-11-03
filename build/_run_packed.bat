@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo ==== RUN1 packed col_back=1 ====
set NINFER_MTP_PACKED_FINAL=1
set NINFER_MTP_COL_BACK=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 32768 --max-new 4 --kv bf16 --spec mtp --draft-tokens 3 > build\_packed_c1.txt 2>&1
echo RUN1_DONE
set NINFER_MTP_PACKED_FINAL=
set NINFER_MTP_COL_BACK=
echo ==== RUN2 default(col_back=1 control) ====
set NINFER_MTP_COL_BACK=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 32768 --max-new 4 --kv bf16 --spec mtp --draft-tokens 3 > build\_packed_c1_control.txt 2>&1
echo RUN2_DONE
echo ALLDONE
