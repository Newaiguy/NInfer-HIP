@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set D=D:\Qwen3-27B-Deploy-migrate\llama-hip-official
set M=S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf
%D%\llama-completion.exe -m %M% -f build\lp_1km.txt -no-cnv -n 10 --temp 0 --top-k 1 -c 32768 -ngl 99 --no-warmup --no-display-prompt -t 8 > build\_GL_1km.txt 2>&1
%D%\llama-completion.exe -m %M% -f build\lp_4km.txt -no-cnv -n 10 --temp 0 --top-k 1 -c 32768 -ngl 99 --no-warmup --no-display-prompt -t 8 > build\_GL_4km.txt 2>&1
%D%\llama-completion.exe -m %M% -f build\lp_4ke.txt -no-cnv -n 10 --temp 0 --top-k 1 -c 32768 -ngl 99 --no-warmup --no-display-prompt -t 8 > build\_GL_4ke.txt 2>&1
%D%\llama-completion.exe -m %M% -f build\lp_8km.txt -no-cnv -n 10 --temp 0 --top-k 1 -c 32768 -ngl 99 --no-warmup --no-display-prompt -t 8 > build\_GL_8km.txt 2>&1
%D%\llama-completion.exe -m %M% -f build\lp_8ke.txt -no-cnv -n 10 --temp 0 --top-k 1 -c 32768 -ngl 99 --no-warmup --no-display-prompt -t 8 > build\_GL_8ke.txt 2>&1
%D%\llama-completion.exe -m %M% -f build\lp_16km.txt -no-cnv -n 10 --temp 0 --top-k 1 -c 32768 -ngl 99 --no-warmup --no-display-prompt -t 8 > build\_GL_16km.txt 2>&1
%D%\llama-completion.exe -m %M% -f build\lp_23km.txt -no-cnv -n 10 --temp 0 --top-k 1 -c 32768 -ngl 99 --no-warmup --no-display-prompt -t 8 > build\_GL_23km.txt 2>&1
echo ALLDONE