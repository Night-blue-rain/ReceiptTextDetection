param(
    [Parameter(Mandatory = $true)]
    [string]$Manifest,

    [string]$BasePath = "."
)

$ErrorActionPreference = "Stop"
$base = (Resolve-Path -LiteralPath $BasePath).Path
$count = 0

foreach ($line in Get-Content -LiteralPath $Manifest) {
    if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith("#")) {
        continue
    }

    if ($line -notmatch '^([0-9a-fA-F]{64})\s+(.+)$') {
        throw "Invalid checksum manifest line: $line"
    }

    $expected = $Matches[1].ToLowerInvariant()
    $relative = $Matches[2].Trim()
    $path = [IO.Path]::GetFullPath((Join-Path $base ($relative -replace '/', '\')))
    $basePrefix = $base.TrimEnd('\') + '\'
    if (-not $path.StartsWith($basePrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Manifest path escapes BasePath: $relative"
    }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Missing file: $path"
    }

    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "SHA-256 mismatch: $relative (expected $expected, got $actual)"
    }
    $count++
}

Write-Output "Verified $count file(s)."
