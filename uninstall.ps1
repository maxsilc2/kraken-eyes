$ErrorActionPreference = "SilentlyContinue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$startup = [Environment]::GetFolderPath("Startup")
$shortcutPath = Join-Path $startup "cameyes.lnk"

if (Test-Path $shortcutPath) { Remove-Item $shortcutPath; Write-Host "autostart shortcut removed" }

$runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
$backup = Join-Path $root "cam_autostart_backup.txt"
if (Test-Path $backup) {
    $value = (Get-Content $backup -Raw).Trim()
    Set-ItemProperty -Path $runKey -Name "NZXT.CAM" -Value $value
    Write-Host "NZXT CAM autostart restored"
}

$backup = Join-Path $root "skydimo_autostart_backup.txt"
if (Test-Path $backup) {
    $value = (Get-Content $backup -Raw).Trim()
    Set-ItemProperty -Path $runKey -Name "Skydimo" -Value $value
    Write-Host "SkyDimo autostart restored"
}

$venvDir = (Join-Path $root ".venv") + "\"
$procs = @(Get-CimInstance Win32_Process -Filter "Name='pythonw.exe' OR Name='python.exe'" |
    Where-Object { $_.ExecutablePath -and $_.CommandLine -and
                   $_.ExecutablePath.StartsWith($venvDir, [StringComparison]::OrdinalIgnoreCase) })
$procs = @($procs | Where-Object { $_.CommandLine -match 'supervisor\.py' }) +
         @($procs | Where-Object { $_.CommandLine -match 'app\.py' -and $_.CommandLine -notmatch 'supervisor\.py' })
foreach ($p in $procs) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
Write-Host "cameyes stopped"
