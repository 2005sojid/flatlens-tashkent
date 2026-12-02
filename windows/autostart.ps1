# Both bots start when the computer turns on, even before login. Run from an admin PowerShell:
#   powershell -ExecutionPolicy Bypass -File windows\autostart.ps1           # turn on
#   powershell -ExecutionPolicy Bypass -File windows\autostart.ps1 -Remove   # turn off
param([switch]$Remove)

$root = Resolve-Path "$PSScriptRoot\.."
$bots = @{ "FlatLens labeling bot" = "labeling.bot"; "FlatLens demo bot" = "bot.main" }

foreach ($name in $bots.Keys) {
    if ($Remove) {
        Unregister-ScheduledTask -TaskName $name -Confirm:$false
        continue
    }
    $action = New-ScheduledTaskAction -Execute "$root\.venv\Scripts\pythonw.exe" -Argument "-m $($bots[$name])" -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -AtStartup
    $trigger.Delay = "PT30S"      # wait for the network
    # S4U: works without login, the password is not stored
    $principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType S4U -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
        -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -StartWhenAvailable -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
    Write-Host "$name - autostart is on"
}
