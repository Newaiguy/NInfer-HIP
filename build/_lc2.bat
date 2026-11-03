@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
taskkill /f /im ninfer_mini_nordc.exe 2>nul
timeout /t 2 >nul 2>&1
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ben300.txt -n 64 --temp 0 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LC2.txt 2>&1
echo LC2_DONE
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_sw4k.txt -n 64 --temp 0 -c 8192 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_LC1.txt 2>&1
echo LC1_DONE
llama-tokenize.exe -m %M% -p "The secret verification code is 48213." > D:\ninfer-hip-migrate\build\_TOK1.txt 2>&1
echo TOK1_DONE
echo ALLDONE