$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.IO.Compression

$installer = Join-Path (Split-Path -Parent $PSScriptRoot) 'install.ps1'
$turnqTestRoot = Join-Path ([IO.Path]::GetTempPath()) ('TurnQ installer test ' + [Guid]::NewGuid().ToString('N'))
$turnqTestAssets = Join-Path $turnqTestRoot 'release assets'
$turnqTestReleases = 'https://github.com/MoxxyLabs/TurnQ/releases'
$turnqTestLatest = ''
$turnqTestNewest = ''
$previousLocalAppData = $env:LOCALAPPDATA
$previousExitCode = Get-Variable -Name LASTEXITCODE -Scope Global -ErrorAction SilentlyContinue
$env:LOCALAPPDATA = Join-Path $turnqTestRoot 'local app data'
$prerelease = 'v0.1.0-alpha.1'
$destination = Join-Path $turnqTestRoot 'custom bin'
$binary = Join-Path $destination 'turnq.exe'

# The installer resolves commands from its caller, so this fixture handles every curl invocation.
function curl.exe {
    if ($args[0] -cne '-q') {
        throw 'curl must ignore user configuration.'
    }
    foreach ($option in @('--proto', '--proto-redir')) {
        $optionIndex = [Array]::IndexOf($args, $option)
        if ($optionIndex -lt 0 -or $args[$optionIndex + 1] -cne '=https') {
            throw "curl must restrict $option to HTTPS."
        }
    }
    $global:LASTEXITCODE = 0
    $url = $args[-1]
    if ($url -ceq "$turnqTestReleases/latest") {
        $formatIndex = [Array]::IndexOf($args, '--write-out')
        if ($formatIndex -lt 0 -or $args[$formatIndex + 1] -cne '%{url_effective}') {
            throw 'Stable release lookup must request the effective URL.'
        }
        if ($turnqTestLatest) {
            "$turnqTestReleases/tag/$turnqTestLatest"
        } else {
            $turnqTestReleases
        }
        return
    }
    if ($url -ceq 'https://api.github.com/repos/MoxxyLabs/TurnQ/releases?per_page=1') {
        if ($turnqTestNewest) {
            "[{`"tag_name`": `"$turnqTestNewest`", `"prerelease`": true}]"
        } else {
            $global:LASTEXITCODE = 22
        }
        return
    }

    $match = [regex]::Match($url, "\A$([regex]::Escape($turnqTestReleases))/download/(v[0-9A-Za-z.+-]+)/([0-9A-Za-z._+-]+)\z")
    $outputIndex = [Array]::IndexOf($args, '--output')
    if (-not $match.Success -or $outputIndex -lt 0) {
        throw "Unexpected curl invocation for '$url'."
    }
    $sourceDirectory = Join-Path $turnqTestAssets $match.Groups[1].Value
    $source = Join-Path $sourceDirectory $match.Groups[2].Value
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        $global:LASTEXITCODE = 22
        return
    }
    Copy-Item -LiteralPath $source -Destination $args[$outputIndex + 1]
}

function New-ReleaseFixture {
    param(
        [string] $Tag = $prerelease,
        [AllowEmptyString()]
        [string] $Payload = 'new binary',
        [string] $EntryName = 'turnq.exe',
        [switch] $ExtraEntry,
        [switch] $Symlink
    )

    $assetDirectory = Join-Path $turnqTestAssets $Tag
    $null = [IO.Directory]::CreateDirectory($assetDirectory)
    $archive = Join-Path $assetDirectory "turnq-$Tag-x86_64-pc-windows-msvc.zip"
    $stream = [IO.File]::Open($archive, [IO.FileMode]::Create)
    try {
        $zip = [IO.Compression.ZipArchive]::new($stream, [IO.Compression.ZipArchiveMode]::Create)
        try {
            $entry = $zip.CreateEntry($EntryName)
            if ($Symlink) {
                $entry.ExternalAttributes = 0xA000 -shl 16
            }
            $data = [Text.Encoding]::UTF8.GetBytes($Payload)
            $entryStream = $entry.Open()
            try {
                $entryStream.Write($data, 0, $data.Length)
            } finally {
                $entryStream.Dispose()
            }
            if ($ExtraEntry) {
                $null = $zip.CreateEntry('turnq.exe')
            }
        } finally {
            $zip.Dispose()
        }
    } finally {
        $stream.Dispose()
    }
    $manifest = Join-Path $assetDirectory 'SHA256SUMS'
    $checksum = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    [IO.File]::WriteAllText($manifest, "$checksum  $([IO.Path]::GetFileName($archive))`n")
    @{ Archive = $archive; Manifest = $manifest }
}

function Assert-Installation {
    param([string] $Path, [string] $Payload)

    $files = @(Get-ChildItem -LiteralPath (Split-Path -Parent $Path) -Force)
    if ($files.Count -ne 1 -or $files[0].FullName -cne $Path -or
        [IO.File]::ReadAllText($Path) -cne $Payload) {
        throw "Unexpected installation at '$Path'."
    }
}

function Assert-InstallerFailure {
    param([hashtable] $Parameters, [string] $Message)

    try {
        $null = & $installer @Parameters
    } catch {
        if ($_.Exception.Message -notlike "*$Message*") {
            throw "Expected an error containing '$Message'. Received '$($_.Exception.Message)'."
        }
        return
    }
    throw "Expected an error containing '$Message'. Installation succeeded."
}

try {
    $usage = & $installer -Help
    if ($usage -notlike '*Usage:*') {
        throw 'Expected installer usage.'
    }
    Assert-InstallerFailure @{ Version = 'v1.2.3-alpha.01' } 'Invalid release tag'
    Assert-InstallerFailure @{ Version = 'v../outside' } 'Invalid release tag'
    Assert-InstallerFailure @{ Version = '' } '-Version must not be empty'
    Assert-InstallerFailure @{ InstallDir = '' } '-InstallDir must not be empty'
    Assert-InstallerFailure @{} 'pass -Version TAG'
    $turnqTestLatest = $prerelease
    Assert-InstallerFailure @{} 'pass -Version TAG'
    $turnqTestNewest = 'v1.2.3-alpha.01'
    Assert-InstallerFailure @{} 'pass -Version TAG'
    if (Test-Path -LiteralPath $env:LOCALAPPDATA) {
        throw 'Release lookup failure created an install directory.'
    }

    $turnqTestLatest = ''
    $turnqTestNewest = $prerelease
    $null = New-ReleaseFixture -Payload 'newest prerelease'
    $null = & $installer -NoPathUpdate
    Assert-Installation (Join-Path $env:LOCALAPPDATA 'TurnQ\bin\turnq.exe') 'newest prerelease'

    $turnqTestLatest = 'v1.2.3%2Bbuild.1'
    $null = New-ReleaseFixture -Tag 'v1.2.3+build.1' -Payload 'stable binary'
    $null = & $installer -NoPathUpdate
    Assert-Installation (Join-Path $env:LOCALAPPDATA 'TurnQ\bin\turnq.exe') 'stable binary'

    $null = New-ReleaseFixture -Payload 'first binary'
    $parameters = @{ Version = $prerelease; InstallDir = $destination; NoPathUpdate = $true }
    Push-Location $turnqTestRoot
    try {
        $null = & $installer -Version $prerelease -InstallDir 'custom bin' -NoPathUpdate
    } finally {
        Pop-Location
    }
    Assert-Installation $binary 'first binary'

    $fixture = New-ReleaseFixture -Payload 'updated binary'
    $null = & $installer @parameters
    Assert-Installation $binary 'updated binary'

    [IO.File]::WriteAllText($fixture.Archive, 'changed payload')
    Assert-InstallerFailure $parameters 'SHA-256 mismatch'
    Assert-Installation $binary 'updated binary'

    $fixture = New-ReleaseFixture
    $manifestLine = [IO.File]::ReadAllText($fixture.Manifest)
    foreach ($invalid in @('', ($manifestLine + $manifestLine), $manifestLine.Replace('  ', ' '))) {
        [IO.File]::WriteAllText($fixture.Manifest, $invalid)
        Assert-InstallerFailure $parameters 'exactly one valid SHA-256 entry'
        Assert-Installation $binary 'updated binary'
    }

    $null = New-ReleaseFixture -EntryName '../outside.exe'
    Assert-InstallerFailure $parameters 'exactly one file named turnq.exe'
    Assert-Installation $binary 'updated binary'
    if (Test-Path -LiteralPath (Join-Path $destination 'outside.exe')) {
        throw 'Archive entry escaped the staging directory.'
    }

    $null = New-ReleaseFixture -ExtraEntry
    Assert-InstallerFailure $parameters 'exactly one file named turnq.exe'
    Assert-Installation $binary 'updated binary'

    $null = New-ReleaseFixture -Symlink -Payload '../outside.exe'
    Assert-InstallerFailure $parameters 'nonempty regular file'
    Assert-Installation $binary 'updated binary'

    $null = New-ReleaseFixture -Payload ''
    Assert-InstallerFailure $parameters 'nonempty regular file'
    Assert-Installation $binary 'updated binary'

    # The Path update writes the real user environment, so it runs on CI runners only.
    if ($env:GITHUB_ACTIONS -ceq 'true') {
        $environment = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
        $options = [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
        $hadPath = $environment.GetValueNames() -contains 'Path'
        $savedPath = $environment.GetValue('Path', '', $options)
        $savedKind = if ($hadPath) { $environment.GetValueKind('Path') } else { $null }
        try {
            $environment.SetValue('Path', '%USERPROFILE%\kept', [Microsoft.Win32.RegistryValueKind]::ExpandString)
            $null = New-ReleaseFixture -Payload 'updated binary'
            $output = & $installer -Version $prerelease -InstallDir $destination
            if (@($output)[-1] -notlike "Added $destination to your user Path*") {
                throw "Expected a Path notice. Received '$output'."
            }
            $null = & $installer -Version $prerelease -InstallDir "$destination\"
            $userPath = $environment.GetValue('Path', '', $options)
            if ($userPath -cne "%USERPROFILE%\kept;$destination" -or
                $environment.GetValueKind('Path') -ne [Microsoft.Win32.RegistryValueKind]::ExpandString) {
                throw "Unexpected user Path '$userPath'."
            }

            # `irm ... | iex` runs the installer text itself, with no parameters.
            $turnqTestLatest = ''
            $null = New-ReleaseFixture -Payload 'piped binary'
            $null = & { Invoke-Expression ([IO.File]::ReadAllText($installer)) }
            Assert-Installation (Join-Path $env:LOCALAPPDATA 'TurnQ\bin\turnq.exe') 'piped binary'
        } finally {
            if ($hadPath) {
                $environment.SetValue('Path', $savedPath, $savedKind)
            } else {
                $environment.DeleteValue('Path', $false)
            }
            $environment.Dispose()
        }
    }

    'PowerShell installer tests passed.'
} finally {
    $env:LOCALAPPDATA = $previousLocalAppData
    if ($previousExitCode) {
        $global:LASTEXITCODE = $previousExitCode.Value
    } else {
        Remove-Variable -Name LASTEXITCODE -Scope Global -ErrorAction SilentlyContinue
    }
    if (Test-Path -LiteralPath $turnqTestRoot) {
        Remove-Item -LiteralPath $turnqTestRoot -Recurse -Force
    }
}
