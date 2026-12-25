@echo off
cd /d "%~dp0"
"D:\jieshiqi\envs\yolo\python.exe" launch.py
if errorlevel 1 pause
