@echo off
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\infer_mini_nordc.exe
cd /d D:\ninfer-hip-migrate
echo === A-base-dw2 === >> build\_mmq.txt
set NINFER_MMQ_IQ3S=
set NINFER_MMQ_Q6K=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_mmq.txt 2>&1"
echo === B-mmqIQ3S-dw2 === >> build\_mmq.txt
set NINFER_MMQ_IQ3S=
set NINFER_MMQ_Q6K=
set NINFER_MMQ_IQ3S=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_mmq.txt 2>&1"
echo === C-mmqBoth-dw2 === >> build\_mmq.txt
set NINFER_MMQ_IQ3S=
set NINFER_MMQ_Q6K=
set NINFER_MMQ_IQ3S=1
set NINFER_MMQ_Q6K=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_mmq.txt 2>&1"
echo === D-mmqIQ3S-AR === >> build\_mmq.txt
set NINFER_MMQ_IQ3S=
set NINFER_MMQ_Q6K=
set NINFER_MMQ_IQ3S=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec none >> build\_mmq.txt 2>&1"
echo MMQ_DONE >> build\_mmq.txt