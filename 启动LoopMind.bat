@echo off
chcp 65001 >nul
title LoopMind (灵环) 本地对话服务
cd /d "%~dp0"

set "PORT=8000"
set "HOST=127.0.0.1"
set "URL=http://%HOST%:%PORT%"

set "PY=D:\ProgramData\anaconda3\envs\mybase\python.exe"
if not exist "%PY%" (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        set "PY=%%I"
        goto :found_py
    )
    echo [错误] 未找到 Python 环境，请先安装或激活 mybase 环境。
    pause
    exit /b 1
)
:found_py

"%PY%" -c "import socket, sys; s=socket.socket(); s.settimeout(0.2); rc=s.connect_ex(('%HOST%', %PORT%)); s.close(); sys.exit(0 if rc==0 else 1)" >nul 2>&1
if %errorlevel%==0 (
    echo [LoopMind] 检测到服务已在 %URL% 运行，正在直接打开浏览器...
    start "" "%URL%"
    timeout /t 2 /nobreak >nul
    exit /b 0
)

echo [LoopMind] 正在极速启动本地推理服务 (%URL%)，启动完成后将自动打开浏览器...
echo [LoopMind] 关闭此窗口即可停止服务。
echo.
"%PY%" -u scripts\serve_web.py --host %HOST% --port %PORT% --open-browser

if not %errorlevel%==0 (
    echo.
    echo [LoopMind] 服务异常退出（退出码 %errorlevel%）。
    pause
)
