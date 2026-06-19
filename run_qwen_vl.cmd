@echo off
setlocal

set "ROOT=%~dp0"
set "HF_HOME=%ROOT%.hf-cache"
set "TRANSFORMERS_CACHE=%HF_HOME%\transformers"
set "LOCALAPPDATA=%ROOT%.localappdata"
set "APPDATA=%ROOT%.localappdata"

"%ROOT%.venv\Scripts\python.exe" "%ROOT%scripts\chat_qwen_vl.py" %*
