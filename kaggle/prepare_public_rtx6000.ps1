# User-run tests, then clean-source packaging in a separate explicit stage.
param([ValidateSet('Test', 'Package')][string]$Stage = 'Test')
$ErrorActionPreference = 'Stop'
$rtxRepo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $rtxRepo
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$rtxPython = Join-Path $rtxRepo '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $rtxPython -PathType Leaf)) { throw 'Missing project .venv Python' }
$rtxPrepareDir = Join-Path $rtxRepo ('outputs/public_rtx_prepare_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $rtxPrepareDir -ErrorAction Stop | Out-Null
$rtxLog = Join-Path $rtxPrepareDir 'prepare.log'
function Invoke-RtxPython {
    param([string[]]$PythonArgs)
    $rtxPreviousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $rtxPython @PythonArgs 2>&1 | Tee-Object -FilePath $rtxLog -Append
        $rtxExit = $LASTEXITCODE
    }
    finally { $ErrorActionPreference = $rtxPreviousPreference }
    if ($rtxExit -ne 0) { throw "Preparation failed ($rtxExit). See $rtxLog" }
}
if ($Stage -eq 'Test') {
    # Refresh source-embedding golden files before testing, then review/commit them.
    Invoke-RtxPython -PythonArgs @('-B', 'kaggle/shared/build_next_notebooks.py')
    Invoke-RtxPython -PythonArgs @('-B', 'kaggle/shared/build_public_rtx6000_notebook.py')
    Invoke-RtxPython -PythonArgs @('-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v')
    Write-Host 'Test stage finished. Review and commit intended source changes yourself; do not commit data/results/weights.'
    Write-Host 'After the checkout is clean, run this script with -Stage Package.'
}
else {
    # Enforce a clean checkout BEFORE producing any upload bundle.
    $rtxDirty = & git status --porcelain --untracked-files=all
    if ($LASTEXITCODE -ne 0) { throw 'Cannot read Git status' }
    if ($rtxDirty) { throw 'Source is not clean. Review/test/commit before packaging; no bundle created.' }
    $rtxBundleDir = Join-Path $rtxPrepareDir 'upload'
    Invoke-RtxPython -PythonArgs @('-B', 'kaggle/shared/build_public_rtx6000_notebook.py', '--package', '--output-dir', $rtxBundleDir)
    Write-Host "Upload new code Dataset: $(Join-Path $rtxBundleDir 'cirr_code.zip')"
    Write-Host "Import notebook from the SAME folder: $rtxBundleDir"
}
Write-Host "Preparation log: $rtxLog"
