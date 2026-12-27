@echo off
setlocal
set "studio=%USERPROFILE%\Documents\Cline\MCP\mcp-photoshop-server\studio_dashboard.py"
if exist "%~dp0studio_dashboard.py" set "studio=%~dp0studio_dashboard.py"
"%LOCALAPPDATA%\Programs\Python\Python310\pythonw.exe" -B "%studio%"
