@echo off
title Upload Watermark Remover Studio to GitHub
powershell -ExecutionPolicy Bypass -File "%~dp0upload_to_github.ps1"
echo.
pause
