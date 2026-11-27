@echo off
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
python -m experiments.chat --model models/LFM3-1.7B-SHRF %*
pause
