#requires -Version 5.1
param(
    [ValidateSet('auto', '5090', 'a100', 'cpu')]
    [string]$Gpu = 'auto'
)

$ErrorActionPreference = 'Stop'
if (-not (Get-Command uv -CommandType Application -ErrorAction SilentlyContinue)) {
    throw 'Install uv with "winget install --id astral-sh.uv -e", then reopen PowerShell.'
}

$Gpu = $Gpu.ToLowerInvariant()
if ($Gpu -eq 'auto') {
    if (Get-Command nvidia-smi -CommandType Application -ErrorAction SilentlyContinue) {
        $capabilities = nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        if ($LASTEXITCODE -ne 0 -or -not $capabilities) {
            throw 'Cannot query NVIDIA GPUs. Check the driver or specify -Gpu 5090, a100 or cpu.'
        }
        # Use cu128 when any installed GPU is Blackwell or newer.
        $Gpu = 'a100'
        foreach ($capability in $capabilities) {
            if ($capability -notmatch '^(\d+)\.\d+$') {
                throw "Unknown compute capability '$capability'. Specify -Gpu 5090, a100 or cpu."
            }
            if ([int]$Matches[1] -ge 10) { $Gpu = '5090' }
        }
    } else {
        Write-Warning 'nvidia-smi not found. Selecting CPU. For RTX 5090 use -Gpu 5090.'
        $Gpu = 'cpu'
    }
}

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $syncArgs = @('sync', '--locked')
    if ($Gpu -ne 'cpu') { $syncArgs += @('--group', $Gpu) }
    Write-Host "[setup] uv $syncArgs"
    # uv reports progress on stderr. Check its exit code even with redirected logs.
    $ErrorActionPreference = 'Continue'
    uv @syncArgs
    if ($LASTEXITCODE -ne 0) { throw 'uv sync failed.' }

    # Keep the selected wheel. A plain uv run can resync to the default CPU build.
    @'
import sys
import torch

group = sys.argv[1]
print(f"[setup] torch {torch.__version__} | CUDA {torch.version.cuda}")
if group != "cpu":
    expected = {"5090": "12.8", "a100": "12.6"}[group]
    if torch.version.cuda != expected or not torch.cuda.is_available():
        raise SystemExit(f"CUDA {expected} unavailable. Check your NVIDIA driver and GPU group.")
    major, minor = torch.cuda.get_device_capability()
    print(f"[setup] {torch.cuda.get_device_name()} | sm_{major}{minor}")
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
'@ | uv run --no-sync python - $Gpu
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch device check failed.' }

    $ErrorActionPreference = 'Stop'
    New-Item -ItemType Directory -Force -Path 'conf/local' | Out-Null
    & (Join-Path $PSScriptRoot 'kedro.ps1') registry list
    if ($LASTEXITCODE -ne 0) { throw 'Kedro pipeline check failed.' }
} finally {
    Pop-Location
}
