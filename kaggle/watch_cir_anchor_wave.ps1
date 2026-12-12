param(
    [Parameter(Mandatory)][string]$Bundle,
    [ValidateRange(1, 24)][int]$MaxHours = 12,
    [ValidateRange(1, 3)][int]$MaxConcurrent = 2
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$bundlePath = (Resolve-Path -LiteralPath $Bundle).Path
$artifactRoot = (Resolve-Path -LiteralPath 'artifacts/kaggle').Path
if (-not $bundlePath.StartsWith($artifactRoot + [IO.Path]::DirectorySeparatorChar,
        [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Bundle must be under artifacts/kaggle.'
}
$log = Join-Path $bundlePath 'fresh-launch.log'
$receipts = Join-Path $bundlePath 'fresh-receipts'
New-Item -ItemType Directory -Path $receipts -Force | Out-Null

function Write-ProgressLog([string]$Message) {
    Add-Content -LiteralPath $log -Encoding utf8 -Value "$(Get-Date -Format o) $Message"
}

function Use-KaggleProfile([string]$Owner) {
    if ($Owner -notin @('thngtrnnhquc', 'ducphuc16', 'thienkimtranvan')) {
        throw 'Unexpected owner in judge plan.'
    }
    $profileDir = Join-Path '.cs419/kaggle' $Owner
    $plain = Join-Path $profileDir 'access_token'
    if (Test-Path -LiteralPath $plain -PathType Leaf) {
        $env:KAGGLE_API_TOKEN = (Get-Content -Raw -LiteralPath $plain).Trim()
        return
    }
    $encrypted = Join-Path $profileDir 'access_token.dpapi'
    $secure = (Get-Content -Raw -LiteralPath $encrypted).Trim() | ConvertTo-SecureString
    $handle = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $env:KAGGLE_API_TOKEN = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($handle)
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($handle)
    }
}

function Invoke-Kaggle([string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    $lines = & kaggle -W @Arguments 2>&1 | ForEach-Object { $_.ToString() }
    return @{ Code = $LASTEXITCODE; Output = ($lines -join [Environment]::NewLine) }
}

function Get-KernelStatus([string]$Kernel) {
    $response = Invoke-Kaggle @('kernels', 'status', $Kernel)
    if ($response.Output -match 'KernelWorkerStatus\.([A-Z_]+)') { return $Matches[1] }
    return 'API_RETRY'
}

$miner = 'thngtrnnhquc/cirr-hard-mining-s1-rerank8b'
$deadline = (Get-Date).AddHours($MaxHours)
try {
    Use-KaggleProfile 'thngtrnnhquc'
    $lastStatus = ''
    do {
        $status = Get-KernelStatus $miner
        if ($status -ne $lastStatus) {
            Write-ProgressLog "Miner status $status"
            $lastStatus = $status
        }
        if ($status -in @('ERROR', 'CANCELLED', 'COMPETITION_RULES_NOT_ACCEPTED')) {
            throw "Mining stopped in state $status."
        }
        if ($status -eq 'COMPLETE') { break }
        if ((Get-Date) -ge $deadline) { throw 'Timed out waiting for the mining artifact.' }
        Start-Sleep -Seconds 60
    } while ($true)

    $download = Join-Path $bundlePath 'mining-output'
    $zip = Join-Path $download 'cirr-s1-mining-review.zip'
    New-Item -ItemType Directory -Path $download -Force | Out-Null
    if (-not (Test-Path -LiteralPath $zip -PathType Leaf)) {
        for ($attempt = 1; $attempt -le 3; $attempt++) {
            $result = Invoke-Kaggle @('kernels', 'output', "$miner/1", '-p', $download,
                '--file-pattern', '^cirr-s1-mining-review\.zip$', '--page-size', '100')
            if ($result.Code -eq 0 -and (Test-Path -LiteralPath $zip -PathType Leaf)) { break }
            if ($attempt -lt 3) { Start-Sleep -Seconds 30 }
        }
    }
    if (-not (Test-Path -LiteralPath $zip -PathType Leaf)) { throw 'Mining ZIP is unavailable.' }
    & python -B (Join-Path $PSScriptRoot 'build_cir_anchor_rejudge.py') --output $bundlePath --fresh-mining $zip
    if ($LASTEXITCODE -ne 0) { throw 'Fresh shard validation failed before upload.' }
    $plan = Get-Content -Raw -LiteralPath (Join-Path $bundlePath 'judge-plan.json') | ConvertFrom-Json
    $shards = @($plan.shards | Where-Object cohort_reason -eq 'fresh_s1_rerank8b_hard')
    if ($shards.Count -ne 6) { throw 'Expected six fresh notebooks.' }
    Write-ProgressLog "Verified $($plan.fresh_query_count) fresh S1/8B queries and six notebooks."

    $published = @{}
    $deferred = @{}
    foreach ($file in Get-ChildItem -LiteralPath $receipts -File -Filter '*.json') {
        $record = Get-Content -Raw -LiteralPath $file.FullName | ConvertFrom-Json
        $published[$record.id] = $true
    }
    $activeHistorical = @($plan.shards | Where-Object cohort_reason -eq 'previous_32b_anchor_negative')
    $doneStates = @('COMPLETE', 'ERROR', 'CANCELLED', 'COMPETITION_RULES_NOT_ACCEPTED')
    do {
        $pending = @($shards | Where-Object { -not $published.ContainsKey($_.id) })
        if (-not $pending.Count) { break }
        if ((Get-Date) -ge $deadline) { throw "Timed out before pushing $($pending.Count) fresh notebooks." }
        foreach ($account in ($pending | Group-Object { $_.id.Split('/')[0] })) {
            $owner = $account.Name
            Use-KaggleProfile $owner
            $tracked = @($activeHistorical.id) + @($published.Keys)
            $running = @($tracked | Where-Object {
                $_.StartsWith("$owner/") -and (Get-KernelStatus $_) -notin $doneStates
            }).Count
            foreach ($shard in $account.Group) {
                if ($running -ge $MaxConcurrent) { break }
                if ($deferred[$shard.id] -and $deferred[$shard.id] -gt (Get-Date)) { break }
                $slug = $shard.id.Split('/')[1]
                $receipt = Join-Path $receipts "$slug.json"
                $folder = Join-Path $bundlePath $shard.path
                $meta = Get-Content -Raw -LiteralPath (Join-Path $folder 'kernel-metadata.json') | ConvertFrom-Json
                $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $folder $meta.code_file)).Hash.ToLowerInvariant()
                if ($meta.id -ne $shard.id -or $hash -ne $shard.notebook_sha256 -or -not $meta.is_private) {
                    throw "Bundle metadata changed for $($shard.id)."
                }
                $response = Invoke-Kaggle @('kernels', 'push', '-p', $folder, '--accelerator', 'NvidiaRtxPro6000',
                    '--timeout', '18000')
                if ($response.Output -match 'Kernel version (\d+) successfully pushed') {
                    $version = [int]$Matches[1]
                    @{ id = $shard.id; version = $version; queries = $shard.query_count; accepted_at = (Get-Date -Format o) } |
                        ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
                    $published[$shard.id] = $true
                    $running++
                    Write-ProgressLog "Accepted $($shard.id) version $version ($($shard.query_count) queries)."
                } else {
                    $state = Get-KernelStatus $shard.id
                    if ($state -ne 'API_RETRY') {
                        @{ id = $shard.id; status = $state; queries = $shard.query_count } |
                            ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
                        $published[$shard.id] = $true
                        $running += [int]($state -notin $doneStates)
                        Write-ProgressLog "Kaggle finds $($shard.id) in state $state."
                    } else {
                        $deferred[$shard.id] = (Get-Date).AddMinutes(5)
                        Write-ProgressLog "Push unconfirmed for $($shard.id) (CLI exit $($response.Code)). Retrying."
                        break
                    }
                }
            }
        }
        if (@($shards | Where-Object { -not $published.ContainsKey($_.id) }).Count) { Start-Sleep -Seconds 60 }
    } while ($true)
    Write-ProgressLog 'All six fresh notebook uploads confirmed.'
} catch {
    Write-ProgressLog $_.Exception.Message
    throw
} finally {
    Remove-Item Env:KAGGLE_API_TOKEN -ErrorAction SilentlyContinue
}
