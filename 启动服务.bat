@echo off
chcp 65001 >nul 2>&1
title OpenVINO Manager - 启动服务

echo ============================================================
echo   OpenVINO Manager 启动脚本
echo ============================================================
echo.

cd /d "d:\dev\OpenVINO"

:: 启动管理后端 (端口 9000)
echo [1/2] 正在启动管理后端 (端口 9000) ...
start "OpenVINO-Backend" cmd /c "chcp 65001 >nul 2>&1 && cd /d d:\dev\OpenVINO && python management_server.py"
echo       管理后端已启动

:: 等待后端就绪
echo       等待后端就绪 ...
:wait_backend
timeout /t 1 /nobreak >nul
curl -s -o nul -w "" http://localhost:9000/api/health >nul 2>&1
if errorlevel 1 goto wait_backend
echo       后端已就绪

:: 启动前端 (端口 5173)
echo.
echo [2/2] 正在启动前端开发服务器 (端口 5173) ...
start "OpenVINO-Frontend" cmd /c "chcp 65001 >nul 2>&1 && cd /d d:\dev\OpenVINO\frontend && npm run dev"

:: 等待前端就绪
echo       等待前端就绪 ...
:wait_frontend
timeout /t 1 /nobreak >nul
curl -s -o nul -w "" http://localhost:5173 >nul 2>&1
if errorlevel 1 goto wait_frontend
echo       前端已就绪

echo.
echo ============================================================
echo   所有服务已启动！
echo   前端地址: http://localhost:5173
echo   后端地址: http://localhost:9000
echo ============================================================
echo.

:: 自动打开浏览器
echo 正在打开浏览器 ...
start http://localhost:5173

echo.
echo 按任意键关闭此窗口（服务会继续在后台运行）...
pause >nul
