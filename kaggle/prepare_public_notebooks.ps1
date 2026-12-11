# User-run source generation and tests only; no model, commit, package or upload.
param([string[]]$Experiments = @('bge', 'clipstral', 'siglip2'))
$ErrorActionPreference = 'Stop'
$publicRepo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $publicRepo
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$publicLogDir = Join-Path $publicRepo ('outputs/public_prepare_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $publicLogDir -ErrorAction Stop | Out-Null
$publicPython = Join-Path $publicRepo '.venv/Scripts/python.exe'
$publicLog = Join-Path $publicLogDir 'prepare.log'
if (-not (Test-Path -LiteralPath $publicPython -PathType Leaf)) { throw 'Missing project .venv Python' }
function Invoke-PublicPython {
    param([string[]]$PythonArgs)
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $publicPython @PythonArgs 2>&1 | Tee-Object -FilePath $publicLog -Append
        $publicExit = $LASTEXITCODE
    }
    finally { $ErrorActionPreference = $previousPreference }
    if ($publicExit -ne 0) { throw "Preparation failed ($publicExit). See $publicLog" }
}
Invoke-PublicPython -PythonArgs @('-B', 'kaggle/shared/build_next_notebooks.py')
$publicBuildArgs = @('-B', 'kaggle/shared/build_public_notebooks.py', '--experiments') + $Experiments
Invoke-PublicPython -PythonArgs $publicBuildArgs
Invoke-PublicPython -PythonArgs @('-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v')
Write-Host "Tests finished. Log: $publicLog"
Write-Host 'EXPERIMENT notebooks run without a commit; download predictions/metrics/logs after inference.'
Write-Host 'Submission mode is separate and requires reviewed clean source; no automatic commit or upload.'
