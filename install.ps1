[CmdletBinding()]
param(
    [string] $Version,

    [string] $InstallDir,

    [switch] $NoPathUpdate,

    [switch] $Help
)

$ErrorActionPreference = 'Stop'

# Checked here and not with a validation attribute: `irm ... | iex` runs this
# text with the parameters unset, and PowerShell refuses such an attribute then.
foreach ($name in 'Version', 'InstallDir') {
    if ($PSBoundParameters.ContainsKey($name) -and -not $PSBoundParameters[$name]) {
        throw "-$name must not be empty."
    }
}

if ($Help) {
    @'
Usage: .\install.ps1 [-Version TAG] [-InstallDir DIR] [-NoPathUpdate]

Install TurnQ for the current user on x64 Windows.
  -Version TAG     Use this release tag, including the leading v.
                   Default: the latest stable release, or the newest
                   prerelease while there is no stable one.
  -InstallDir DIR  Destination directory. Default: $env:LOCALAPPDATA\TurnQ\bin.
  -NoPathUpdate    Do not add the destination directory to your user Path.
  -Help            Show this help.
'@
    return
}

$number = '(0|[1-9][0-9]*)'
$identifier = "($number|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
$core = "v$number\.$number\.$number"
$prerelease = "(-$identifier(\.$identifier)*)?"
$build = '(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?'
if ($Version -and $Version -cnotmatch "\A$core$prerelease$build\z") {
    throw "Invalid release tag '$Version'. Use a tag such as v0.1.0-alpha.1."
}

if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT -or
    [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') {
    throw 'This installer requires x64 Windows.'
}
if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) {
    throw 'curl.exe is required.'
}

function Invoke-ReleaseDownload {
    param([string[]] $Arguments, [string] $FailureMessage)

    & curl.exe -q --globoff --proto '=https' --proto-redir '=https' --tlsv1.2 `
        --location --max-redirs 10 --fail --silent --show-error --retry 2 `
        --connect-timeout 15 @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw $FailureMessage
    }
}

$releases = 'https://github.com/MoxxyLabs/TurnQ/releases'
if (-not $Version) {
    $noRelease = 'Could not find a TurnQ release. To choose one, pass -Version TAG.'
    $stable = ''
    try {
        $releaseUrl = Invoke-ReleaseDownload -Arguments @(
            '--output', 'NUL', '--write-out', '%{url_effective}', "$releases/latest"
        ) -FailureMessage $noRelease
        if ($releaseUrl -clike "$releases/tag/*") {
            $stable = $releaseUrl.Substring("$releases/tag/".Length) -replace '%2B', '+'
        }
    } catch {
    }
    if ($stable -cmatch "\A$core$build\z") {
        $Version = $stable
    } else {
        # GitHub names no latest release while every release is a prerelease.
        $newest = Invoke-ReleaseDownload -Arguments @(
            'https://api.github.com/repos/MoxxyLabs/TurnQ/releases?per_page=1'
        ) -FailureMessage $noRelease
        $tag = ($newest | Out-String | ConvertFrom-Json)[0].tag_name
        if ($tag -cnotmatch "\A$core$prerelease$build\z") {
            throw $noRelease
        }
        $Version = $tag
    }
}

if (-not $InstallDir) {
    if (-not $env:LOCALAPPDATA) {
        throw 'Set LOCALAPPDATA or pass -InstallDir DIR.'
    }
    $InstallDir = Join-Path $env:LOCALAPPDATA 'TurnQ\bin'
}
$provider = $null
$drive = $null
$InstallDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath(
    $InstallDir, [ref] $provider, [ref] $drive
)
if ($provider.Name -ne 'FileSystem') {
    throw '-InstallDir must be a filesystem path.'
}

$asset = "turnq-$Version-x86_64-pc-windows-msvc.zip"
$assetRoot = "$releases/download/$Version"
$null = [IO.Directory]::CreateDirectory($InstallDir)
$stage = Join-Path $InstallDir ('.turnq-install.' + [Guid]::NewGuid().ToString('N'))
$null = [IO.Directory]::CreateDirectory($stage)
try {
    $manifestPath = Join-Path $stage 'SHA256SUMS'
    $archivePath = Join-Path $stage $asset
    $candidate = Join-Path $stage 'turnq.exe'
    $destination = Join-Path $InstallDir 'turnq.exe'

    Invoke-ReleaseDownload -Arguments @('--output', $manifestPath, "$assetRoot/SHA256SUMS") `
        -FailureMessage "Could not download SHA256SUMS for $Version."
    $escapedAsset = [regex]::Escape($asset)
    $entries = @(Get-Content -LiteralPath $manifestPath | Where-Object {
        $_ -cmatch "\A\s*\S+\s+$escapedAsset(?:\s|\z)"
    })
    $record = if ($entries.Count -eq 1) {
        [regex]::Match($entries[0], "\A([0-9a-fA-F]{64})  $escapedAsset\z")
    }
    if ($null -eq $record -or -not $record.Success) {
        throw "SHA256SUMS must contain exactly one valid SHA-256 entry for $asset."
    }
    Invoke-ReleaseDownload -Arguments @('--output', $archivePath, "$assetRoot/$asset") `
        -FailureMessage "Could not download $asset."
    if ((Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash -ne $record.Groups[1].Value) {
        throw "SHA-256 mismatch for $asset."
    }

    # Stream only the one expected entry to a new regular file in the staging directory.
    Add-Type -AssemblyName System.IO.Compression
    $zipStream = [IO.File]::OpenRead($archivePath)
    try {
        $zip = [IO.Compression.ZipArchive]::new($zipStream, [IO.Compression.ZipArchiveMode]::Read)
        try {
            if ($zip.Entries.Count -ne 1 -or $zip.Entries[0].FullName -cne 'turnq.exe') {
                throw "$asset must contain exactly one file named turnq.exe."
            }
            $entry = $zip.Entries[0]
            $attributes = $entry.ExternalAttributes
            $type = ($attributes -shr 16) -band 0xF000
            if (($attributes -band 0x410) -or ($type -ne 0 -and $type -ne 0x8000) -or $entry.Length -eq 0) {
                throw "$asset must contain a nonempty regular file named turnq.exe."
            }
            $inputStream = $entry.Open()
            try {
                $outputStream = [IO.File]::Open($candidate, [IO.FileMode]::CreateNew)
                try {
                    $inputStream.CopyTo($outputStream)
                    if ($outputStream.Length -ne $entry.Length) {
                        throw "Could not extract all of turnq.exe from $asset."
                    }
                } finally {
                    $outputStream.Dispose()
                }
            } finally {
                $inputStream.Dispose()
            }
        } finally {
            $zip.Dispose()
        }
    } finally {
        $zipStream.Dispose()
    }

    $existing = Get-Item -LiteralPath $destination -Force -ErrorAction SilentlyContinue
    if ($existing -and ($existing.Attributes -band ([IO.FileAttributes]::Directory -bor [IO.FileAttributes]::ReparsePoint))) {
        throw "'$destination' must be a regular file."
    }
    if ($existing) {
        [IO.File]::Replace($candidate, $destination, [System.Management.Automation.Language.NullString]::Value)
    } else {
        [IO.File]::Move($candidate, $destination)
    }
    "Installed TurnQ $Version to $destination"
} finally {
    Remove-Item -LiteralPath $stage -Recurse -Force
}

if (-not $NoPathUpdate) {
    # The value is read and written unexpanded, so entries such as %USERPROFILE%\bin stay as they are.
    $environment = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    try {
        $userPath = [string] $environment.GetValue(
            'Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
        )
        $entries = @($userPath -split ';' | Where-Object { $_ })
        $wanted = $InstallDir.TrimEnd('\')
        $present = @($entries | Where-Object {
            [Environment]::ExpandEnvironmentVariables($_).TrimEnd('\') -ieq $wanted
        })
        if ($present.Count -eq 0) {
            $kind = if ($environment.GetValueNames() -contains 'Path') {
                $environment.GetValueKind('Path')
            } else {
                [Microsoft.Win32.RegistryValueKind]::ExpandString
            }
            $environment.SetValue('Path', (($entries + $wanted) -join ';'), $kind)
            # Open programs learn of the change from the broadcast that setting a user variable sends.
            [Environment]::SetEnvironmentVariable('TURNQ_PATH_UPDATED', '1', 'User')
            [Environment]::SetEnvironmentVariable(
                'TURNQ_PATH_UPDATED', [System.Management.Automation.Language.NullString]::Value, 'User'
            )
            "Added $wanted to your user Path. Open a new terminal to run turnq."
        }
    } finally {
        $environment.Dispose()
    }
}
