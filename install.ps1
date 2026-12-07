$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonw = Join-Path $root ".venv\Scripts\pythonw.exe"
$supervisor = Join-Path $root "supervisor.py"
$startup = [Environment]::GetFolderPath("Startup")
$shortcutPath = Join-Path $startup "cameyes.lnk"

if (-not (Test-Path $pythonw)) {
    Write-Host "venv missing, creating..."
    python -m venv (Join-Path $root ".venv")
    & (Join-Path $root ".venv\Scripts\python.exe") -m pip install --quiet --upgrade pip
    & (Join-Path $root ".venv\Scripts\python.exe") -m pip install --quiet -r (Join-Path $root "requirements.txt")
}

$shell = New-Object -ComObject WScript.Shell
$lnk = $shell.CreateShortcut($shortcutPath)
$lnk.TargetPath = $pythonw
$lnk.Arguments = "`"$supervisor`""
$lnk.WorkingDirectory = $root
$lnk.WindowStyle = 7
$lnk.Description = "Eyes on the NZXT Kraken LCD"
$lnk.Save()
Write-Host "autostart shortcut: $shortcutPath"

$runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
$backup = Join-Path $root "cam_autostart_backup.txt"
$value = (Get-ItemProperty -Path $runKey -Name "NZXT.CAM" -ErrorAction SilentlyContinue)."NZXT.CAM"
if ($value) {
    if (-not (Test-Path $backup)) { Set-Content -Path $backup -Value $value -Encoding UTF8 }
    Remove-ItemProperty -Path $runKey -Name "NZXT.CAM" -ErrorAction SilentlyContinue
    Write-Host "NZXT CAM autostart disabled (restored by uninstall.ps1)"
} else {
    Write-Host "NZXT CAM autostart not present"
}

Get-Process -Name "NZXT CAM","cam_helper" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue

$backup = Join-Path $root "skydimo_autostart_backup.txt"
$value = (Get-ItemProperty -Path $runKey -Name "Skydimo" -ErrorAction SilentlyContinue).Skydimo
if ($value) {
    if (-not (Test-Path $backup)) { Set-Content -Path $backup -Value $value -Encoding UTF8 }
    Remove-ItemProperty -Path $runKey -Name "Skydimo" -ErrorAction SilentlyContinue
    Write-Host "SkyDimo autostart disabled (restored by uninstall.ps1)"
} else {
    Write-Host "SkyDimo autostart not present"
}

Get-Process -Name "SkyDimo" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue

$venvDir = (Join-Path $root ".venv") + "\"
$oldProcs = @(Get-CimInstance Win32_Process -Filter "Name='pythonw.exe' OR Name='python.exe'" |
    Where-Object { $_.ExecutablePath -and $_.CommandLine -and
                   $_.ExecutablePath.StartsWith($venvDir, [StringComparison]::OrdinalIgnoreCase) -and
                   $_.CommandLine -match 'supervisor\.py|app\.py' })
$oldSup = @($oldProcs | Where-Object { $_.CommandLine -match 'supervisor\.py' })
$oldApp = @($oldProcs | Where-Object { $_.CommandLine -notmatch 'supervisor\.py' })
foreach ($p in @($oldSup + $oldApp)) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }

# Use WMI to detach the supervisor from the caller's job object.
$cmd = "`"$pythonw`" `"$supervisor`""
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $root }
if ($res.ReturnValue -ne 0) { throw "could not start supervisor (Win32_Process.Create rc=$($res.ReturnValue))" }
Write-Host "cameyes started (supervisor pid=$($res.ProcessId))"
