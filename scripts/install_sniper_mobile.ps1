param([switch]$StartNow)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$launcherPath = Join-Path $repoRoot 'scripts\sniper_mobile.vbs'
$taskAction = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument ('"' + $launcherPath + '"') -WorkingDirectory $repoRoot
$atLogon = New-ScheduledTaskTrigger -AtLogOn -User ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name)
$retry = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
$taskSettings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'SuperNova-Mobile' -Action $taskAction -Trigger @($atLogon, $retry) -Settings $taskSettings -Description 'Private SuperNova phone app and independent notification retries; no sportsbook wagers.' -Force | Out-Null
if ($StartNow) { Start-ScheduledTask -TaskName 'SuperNova-Mobile' }
Write-Output 'SuperNova-Mobile installed. App listens on loopback port 8518.'
