@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
set "X="
set /p "X=choose: "
echo GOT=[!X!]
