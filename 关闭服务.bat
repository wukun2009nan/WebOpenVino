@echo off
chcp 65001 >nul 2>&1
title OpenVINO Manager - 关闭服务

echo ============================================================
echo   OpenVINO Manager 关闭脚本
echo ============================================================
echo.

:: 先通过管理后端停止所有推理服务
echo [1/4] 正在停止所有推理服务 ...
curl -s http://localhost:9000/api/services 2>nul | findstr /c:"service_id" >nul 2>&1
if not errorlevel 1 (
    for /f "tokens=2 delims=:," %%a in ('curl -s http://localhost:9000/api/services 2^>nul ^| findstr /c:"service_id"') do (
        set "sid=%%~a"
        curl -s -X POST "http://localhost:9000/api/services/%%~a/stop" >nul 2>&1
    )
    echo       已通知管理后端停止推理服务
) else (
    echo       没有运行中的推理服务
)

:: 关闭占用 8000-8099 端口的进程（推理服务）
echo.
echo [2/4] 正在清理推理服务进程 (端口 8000-8099) ...
set "killed_inference=0"
for /L %%p in (8000,1,8099) do (
    for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr "LISTENING" ^| findstr ":%%p "') do (
        if not "%%a"=="0" (
            taskkill /PID %%a /F >nul 2>&1
            if not errorlevel 1 (
                set "killed_inference=1"
                echo       已停止进程 PID %%a (端口 %%p^)
            )
        )
    )
)
if "%killed_inference%"=="0" echo       没有需要清理的推理服务进程

:: 关闭管理后端 (端口 9000)
echo.
echo [3/4] 正在关闭管理后端 (端口 9000) ...
set "killed_backend=0"
for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr "LISTENING" ^| findstr ":9000 "') do (
    if not "%%a"=="0" (
        taskkill /PID %%a /F >nul 2>&1
        if not errorlevel 1 (
            set "killed_backend=1"
            echo       已停止管理后端 PID %%a
        )
    )
)
if "%killed_backend%"=="0" echo       管理后端未在运行

:: 关闭前端开发服务器 (端口 5173)
echo.
echo [4/4] 正在关闭前端服务 (端口 5173) ...
set "killed_frontend=0"
for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr "LISTENING" ^| findstr ":5173 "') do (
    if not "%%a"=="0" (
        taskkill /PID %%a /T /F >nul 2>&1
        if not errorlevel 1 (
            set "killed_frontend=1"
            echo       已停止前端服务 PID %%a
        )
    )
)
if "%killed_frontend%"=="0" echo       前端服务未在运行

:: 关闭启动脚本打开的 cmd 窗口
taskkill /FI "WINDOWTITLE eq OpenVINO-Backend*" /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq OpenVINO-Frontend*" /F >nul 2>&1

echo.
echo ============================================================
echo   所有服务已关闭
echo ============================================================
echo.
echo 按任意键关闭此窗口 ...
pause >nul
