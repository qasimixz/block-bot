# Builds the no-install download: a zip with its own Python, the libraries and the bot.
# Friends unzip it and double-click "Start Block Bot.bat"; nothing else to install
# (except Apple's "Apple Devices" app, which provides the iPhone USB driver).
#
# Python comes from this PC's Python 3.13 install (python.exe is signed by the PSF, so
# Smart App Control lets it run) and the libraries from the bot's venv.
# Never copies the signing key, license.key, the Collins word list or screenshots.
#
#   powershell -ExecutionPolicy Bypass -File tools\build_portable.ps1
param([string]$Out = "$env:USERPROFILE\BotBuilds")
$ErrorActionPreference = "Stop"
$src = Split-Path $PSScriptRoot -Parent
$venv = "$env:LOCALAPPDATA\spacebot\venv"
$base = ((Get-Content "$venv\pyvenv.cfg") -match '^home\s*=' -replace '^home\s*=\s*', '').Trim()
$stage = Join-Path $Out "BlockBot"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force "$stage\python", "$stage\bot" | Out-Null

# 1. Python runtime (no pip, tests, docs, headers or IDLE)
Copy-Item "$base\python.exe", "$base\pythonw.exe", "$base\python3.dll", "$base\python313.dll",
          "$base\vcruntime140.dll", "$base\vcruntime140_1.dll", "$base\LICENSE.txt" "$stage\python"
Copy-Item "$base\DLLs" "$stage\python\DLLs" -Recurse
Copy-Item "$base\tcl" "$stage\python\tcl" -Recurse
robocopy "$base\Lib" "$stage\python\Lib" /E /NFL /NDL /NJH /NJS /XD site-packages test idlelib __pycache__ | Out-Null
# 2. Libraries from the venv (no pip, no caches)
robocopy "$venv\Lib\site-packages" "$stage\python\Lib\site-packages" /E /NFL /NDL /NJH /NJS `
    /XD __pycache__ pip "pip-*" | Out-Null

# 3. The bot itself
$skipDirs = @("venv", "__pycache__", "frames", ".claude", "tools", "phone", "video")
$skipFiles = @("app_log.txt", "mode.txt", "license.key", "*.pem", "sowpods.txt", "*.old.py",
               "start.bat", "install.bat", "setup_tunnel_task.ps1", "Phone Control.bat", ".gitignore", "*.mp4", "*.mov", "*.mkv")
robocopy $src "$stage\bot" /E /NFL /NDL /NJH /NJS /XD @skipDirs /XF @skipFiles | Out-Null

# 4. Launcher + readme
@'
@echo off
rem Starts Block Bot with the Python that ships in this folder (no install needed).
cd /d "%~dp0bot"
start "" "%~dp0python\pythonw.exe" app.py
'@ | Set-Content "$stage\Start Block Bot.bat" -Encoding ascii
@'
Block Bot - no install needed

1. Install "Apple Devices" from the Microsoft Store (it has the iPhone USB driver).
2. Plug in the iPhone, unlock it, tap Trust, and set Auto-Lock to Never.
   The phone needs iOS 27+ and Developer Mode on (Settings > Privacy & Security).
   If Developer Mode is missing, run once from this folder:
   python\python.exe -m pymobiledevice3 amfi reveal-developer-mode
3. Double-click "Start Block Bot.bat".
   - If Windows says "Windows protected your PC", click More info > Run anyway.
4. The first time, it shows your Machine ID. Send that to whoever gave you the bot
   to get a key (BB1-...), paste it in, and press Begin.
5. Press Begin, then open a game. Approve the Windows admin prompt the first time:
   that starts the iPhone link.

Words mode needs a word list: put a one-word-per-line list at bot\words\sowpods.txt.
'@ | Set-Content "$stage\READ ME FIRST.txt" -Encoding ascii

# 5. Safety check, then zip
$bad = @(Get-ChildItem $stage -Recurse -File | Where-Object {
    $_.Name -in @("license.key", "private_key.pem", "sowpods.txt") }) +
    @(Get-ChildItem "$stage\bot" -Recurse -File -Filter *.pem)
if ($bad) { throw "refusing to zip, secret/excluded files found: $($bad.FullName -join ', ')" }
$zip = Join-Path $Out "BlockBot-windows.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
tar.exe -a -c -f $zip -C $Out BlockBot
"built $zip  ({0:N0} MB)" -f ((Get-Item $zip).Length / 1MB)
