[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string] $TurnQ
)

# Installs the engine TurnQ pins for Windows from the llama.cpp release, then answers one
# prompt with it through a tiny public model. Needs network access, unlike the other tests.

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$TurnQ = (Resolve-Path -LiteralPath $TurnQ).Path
$root = Join-Path ([IO.Path]::GetTempPath()) ('TurnQ engine test ' + [Guid]::NewGuid().ToString('N'))
$null = [IO.Directory]::CreateDirectory($root)
$saved = @{}
foreach ($name in 'LOCALAPPDATA', 'TURNQ_STATE_DIR', 'TURNQ_CONFIG', 'TURNQ_NO_UPDATE_CHECK') {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name)
}
$env:LOCALAPPDATA = Join-Path $root 'local app data'
$env:TURNQ_STATE_DIR = Join-Path $root 'state'
$env:TURNQ_CONFIG = Join-Path $root 'config.toml'
$env:TURNQ_NO_UPDATE_CHECK = '1'

function Invoke-TurnQ {
    $output = & $TurnQ @args
    if ($LASTEXITCODE -ne 0) {
        throw "turnq $args exited with $LASTEXITCODE. Output: $output"
    }
    $output
}

try {
    $first = Invoke-TurnQ engine install cpu
    if ("$first" -notlike 'Installed llama.cpp*') {
        throw "Expected an install report. Received '$first'."
    }
    $recordPath = Join-Path $env:LOCALAPPDATA 'TurnQ\engine\engine.json'
    $record = Get-Content -LiteralPath $recordPath -Raw | ConvertFrom-Json
    if ($record.backend -cne 'cpu' -or -not (Test-Path -LiteralPath $record.server -PathType Leaf)) {
        throw "Unexpected engine record: $($record | ConvertTo-Json -Compress)"
    }
    # This runner has no graphics card, so the build picked for it is the one in place.
    $second = Invoke-TurnQ engine install
    if ("$second" -notlike 'Kept the installed llama.cpp*') {
        throw "Expected the installed build to be kept. Received '$second'."
    }

    $model = Join-Path $root 'stories260K.gguf'
    & curl.exe -q --proto '=https' --proto-redir '=https' --fail --silent --show-error --location `
        --retry 3 --output $model 'https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf'
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not download the test model.'
    }
    $expected = '270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d'
    if ((Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash -ne $expected) {
        throw 'SHA-256 mismatch for the test model.'
    }

    # The profile names the engine the way setup writes it. TurnQ resolves it to the installed build.
    $config = @"
schema = 1
default_profile = "local"

[models.tiny]
file = '$model'

[profiles.local]
provider = "llama.cpp"
engine = "llama-server"
model = "tiny"
context_tokens = 2048
max_output_tokens = 24
"@
    [IO.File]::WriteAllText($env:TURNQ_CONFIG, $config)

    $doctor = (& $TurnQ doctor) -join "`n"
    if ($doctor -notlike "*$($record.server)*") {
        throw "doctor does not name the installed engine:`n$doctor"
    }
    $memory = ((& $TurnQ doctor --json) -join "`n" | ConvertFrom-Json).host_ram_gb
    if (-not ($memory -ge 2)) {
        throw "doctor did not detect the system memory. It reported '$memory'."
    }
    "Detected $memory GB of system memory."

    $reply = (Invoke-TurnQ run 'Once upon a time') -join "`n"
    if (-not $reply.Trim()) {
        throw 'The engine returned an empty reply.'
    }
    "Reply from the engine: $($reply.Trim())"
    'Windows engine test passed.'
} finally {
    & $TurnQ engine stop *> $null
    foreach ($name in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name])
    }
    if (Test-Path -LiteralPath $root) {
        Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue
    }
}
