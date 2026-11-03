@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-cli.exe -m %M% -f D:\ninfer-hip-migrate\build\p_sw4k.txt -n 64 --temp 0 -c 8192 -ngl 99 --no-warmup -no-cnv --no-display-prompt -st > D:\ninfer-hip-migrate\build\_LC1.txt 2>&1
echo LC1_DONE
llama-cli.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ben300.txt -n 64 --temp 0 -c 4096 -ngl 99 --no-warmup -no-cnv --no-display-prompt -st > D:\ninfer-hip-migrate\build\_LC2.txt 2>&1
echo LC2_DONE
echo ALLDONE