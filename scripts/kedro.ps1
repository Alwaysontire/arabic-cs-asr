#requires -Version 5.1
# Pass all Kedro arguments through, including --params and --env.
# UTF-8 keeps Cyrillic and Arabic logs readable when output is redirected.
$uv = Get-Command uv -CommandType Application -ErrorAction Stop
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot) -ErrorAction Stop
try {
    # Windows PowerShell treats redirected progress on stderr as errors.
    $ErrorActionPreference = 'Continue'
    & $uv.Source run --no-sync python -X utf8 -m kedro @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
