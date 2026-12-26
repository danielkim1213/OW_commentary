@echo off
rem Starts the trainer and the client. The two console windows stay minimized; closing a program closes its console.
start "OW trainer" /min "%~dp0run_trainer.bat"
start "OW client" /min "%~dp0run_client.bat"
