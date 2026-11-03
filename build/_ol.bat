@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo0.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_OG0.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo0.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_OL0.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo1.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_OG1.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo1.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_OL1.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo2.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_OG2.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo2.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_OL2.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo4.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_OG4.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo4.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_OL4.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo8.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_OG8.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo8.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_OL8.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo16.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_OG16.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_fo16.txt -no-cnv -n 6 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_OL16.txt 2>&1
echo ALLDONE