@echo off
cd /d D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans0.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_AG0.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans0.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_AL0.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans1.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_AG1.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans1.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_AL1.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans2.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_AG2.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans2.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_AL2.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans3.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_AG3.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans3.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_AL3.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans4.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_AG4.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans4.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_AL4.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans6.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_AG6.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans6.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_AL6.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans8.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_AG8.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans8.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_AL8.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans10.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_AG10.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans10.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_AL10.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans14.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_AG14.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans14.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_AL14.txt 2>&1
llama-tokenize.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans20.txt --ids --no-bos --log-disable > D:\ninfer-hip-migrate\build\_AG20.txt 2>&1
llama-completion.exe -m %M% -f D:\ninfer-hip-migrate\build\p_ans20.txt -no-cnv -n 8 --temp 0 --top-k 1 -c 4096 -ngl 99 --no-warmup --no-display-prompt > D:\ninfer-hip-migrate\build\_AL20.txt 2>&1
echo ALLDONE