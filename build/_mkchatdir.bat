@echo off
set "DST=D:\ninfer-hip-migrate\chat"
if not exist "%DST%" mkdir "%DST%"
copy /y "D:\ninfer-hip-migrate\build\infer_mini_nordc.exe" "%DST%\ninfer_mini_nordc.exe" >nul
copy /y "D:\ninfer-hip-migrate\publish\ninfer-hip\harness\launchers\chat.bat" "%DST%\chat.bat" >nul
> "%DST%\model.txt" echo E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
dir "%DST%"
echo CHAT_DIR_READY
