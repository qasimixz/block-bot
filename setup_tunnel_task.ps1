# Run once as admin: starts the iPhone admin tunnel (pymobiledevice3 remote tunneld) at every
# boot/logon, hidden, with admin rights, restarted by Windows if it stops. Without it the bot
# has to launch the tunnel itself, and Windows' admin prompt for that often hides in the taskbar.
# To remove: Unregister-ScheduledTask -TaskName "BlockBot iPhone tunnel" -Confirm:$false
$ErrorActionPreference = "Stop"
$name = "BlockBot iPhone tunnel"
# (the pip launcher pymobiledevice3.exe is unsigned: Smart App Control blocked it in the task,
# error 0x800711C7. The venv's python.exe is signed and runs the same tool.)
$exe = "$env:LOCALAPPDATA\spacebot\venv\Scripts\python.exe"
$user = "$env:USERDOMAIN\$env:USERNAME"
$log = "$PSScriptRoot\frames\logs\tunnel_task_setup.txt"
try {
    $action = New-ScheduledTaskAction -Execute $exe -Argument "-m pymobiledevice3 remote tunneld"
    $triggers = @((New-ScheduledTaskTrigger -AtStartup), (New-ScheduledTaskTrigger -AtLogOn -User $user))
    # S4U: runs without a window and without storing a password (it only needs the local USB phone)
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Highest
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
        -MultipleInstances IgnoreNew -StartWhenAvailable
    Register-ScheduledTask -TaskName $name -Action $action -Trigger $triggers -Principal $principal `
        -Settings $settings -Description "iPhone tunnel for BlockBot (pymobiledevice3 remote tunneld)" -Force | Out-Null
    # swap the tunnel started by hand this morning for the task's own
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'remote tunneld' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep 2
    Start-ScheduledTask -TaskName $name
    "ok $(Get-Date)" | Out-File $log -Encoding utf8
} catch {
    "error: $_" | Out-File $log -Encoding utf8
}
