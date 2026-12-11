# User-run preparation: fail on test errors; retain every previous bundle/result.
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$prepareStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$prepareDir = Join-Path $repoRoot "outputs/next_kaggle_prepare_$prepareStamp"
New-Item -ItemType Directory -Path $prepareDir -ErrorAction Stop | Out-Null
$pythonExe = Join-Path $repoRoot '.venv/Scripts/python.exe'
$consoleLog = Join-Path $prepareDir 'prepare_console.log'
if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    throw 'Missing .venv/Scripts/python.exe; use the existing project environment.'
}
function Invoke-LoggedPython {
    param([string[]]$PythonArgs)
    $savedPreference = $ErrorActionPreference
    try {
        # Windows PowerShell treats normal unittest stderr as NativeCommandError.
        $ErrorActionPreference = 'Continue'
        & $pythonExe @PythonArgs 2>&1 | Tee-Object -FilePath $consoleLog -Append
        $pythonExitCode = $LASTEXITCODE
    }
    finally { $ErrorActionPreference = $savedPreference }
    if ($pythonExitCode -ne 0) { throw "Python failed ($pythonExitCode); stop preparation. See $consoleLog" }
}
Invoke-LoggedPython -PythonArgs @('-B', 'kaggle/shared/build_next_notebooks.py')
Invoke-LoggedPython -PythonArgs @('-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v')
$bundleDir = Join-Path $prepareDir 'bge_depth_v4'
Invoke-LoggedPython -PythonArgs @('-B', 'scripts/package_kaggle_components.py', '--component', 'code', '--output-dir', $bundleDir)
Write-Host "READY: Import the two notebooks under kaggle/rtx6000_offline and kaggle/t4x2_online."
Write-Host "RTX new code Dataset ZIP: $(Join-Path $bundleDir 'cirr_code.zip')"
Write-Host "Preparation log: $consoleLog"
