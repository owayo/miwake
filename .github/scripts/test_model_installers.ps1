# Exercise the model installers against fixed releases served from file:// URLs.
#
#   pwsh .github/scripts/test_model_installers.ps1 [-Installer bat|sh] [-Shell sh]
#
# The test releases contain both model files, a default set and SHA256SUMS. The installers check
# checksums, so the models need not load.
param(
    [ValidateSet('bat', 'sh')]
    [string]$Installer = $(if ($IsWindows -or $env:OS -eq 'Windows_NT') { 'bat' } else { 'sh' }),
    [string]$Shell = 'sh'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot)
$work = Join-Path ([IO.Path]::GetTempPath()) ('miwake installers ' + [guid]::NewGuid().ToString('N'))
$releasedSet = [IO.File]::ReadAllBytes((Join-Path $root '.github/model-inputs/OCR-DEFAULT-SET.txt'))
$names = 'miwake-ocr-ja.mwk', 'miwake-det-db-small.mwk', 'miwake-ocr-default.txt'

function New-Release([string]$Name, [hashtable]$Files, [hashtable]$Listed = @{}) {
    # $Listed replaces the content that SHA256SUMS is computed from (a file that fails its check).
    $dir = Join-Path $work $Name
    New-Item -ItemType Directory -Path $dir | Out-Null
    $sums = foreach ($file in ($Files.Keys | Sort-Object)) {
        $bytes = $Files[$file]
        if ($bytes -is [string]) { $bytes = [Text.Encoding]::UTF8.GetBytes($bytes) }
        [IO.File]::WriteAllBytes((Join-Path $dir $file), $bytes)
        $summed = if ($Listed.ContainsKey($file)) { [Text.Encoding]::UTF8.GetBytes($Listed[$file]) } else { $bytes }
        $hash = [BitConverter]::ToString([Security.Cryptography.SHA256]::HashData($summed)).Replace('-', '').ToLower()
        "$hash  $file"
    }
    [IO.File]::WriteAllText((Join-Path $dir 'SHA256SUMS'), (($sums -join "`n") + "`n"))
    # A cast ([uri]$dir) reads an absolute Unix path as a relative URI, which has no AbsoluteUri.
    [uri]::new($dir, [UriKind]::Absolute).AbsoluteUri
}

function Invoke-Installer([string]$Release, [string]$ModelDir) {
    # Without a release URL the installers download the latest release.
    if ($Release -notlike 'file:///*') { throw "Not a fixed release: <$Release>" }
    $env:MIWAKE_OCR_RELEASE_URL = $Release
    if ($PSBoundParameters.ContainsKey('ModelDir')) {
        $env:MIWAKE_MODEL_DIR = $ModelDir
    } else {
        Remove-Item Env:MIWAKE_MODEL_DIR -ErrorAction Ignore
    }
    try {
        Push-Location $work
        if ($Installer -eq 'bat') { & (Join-Path $root 'install_ocr_model.bat') 2>&1 | Out-Host } else { & $Shell (Join-Path $root 'install_ocr_model.sh') 2>&1 | Out-Host }
        $LASTEXITCODE
    } finally {
        Pop-Location
        # An empty value removes the variable in some versions of PowerShell.
        Remove-Item Env:MIWAKE_OCR_RELEASE_URL, Env:MIWAKE_MODEL_DIR -ErrorAction Ignore
    }
}

function Get-State([string]$ModelDir) {
    # Content and time of the installed files, and the names of everything in the directory.
    $all = [string[]]@(Get-ChildItem -LiteralPath $ModelDir -Force | ForEach-Object Name)
    [Array]::Sort($all, [StringComparer]::Ordinal)
    $state = [ordered]@{ all = $all -join ',' }
    foreach ($name in $names) {
        $path = Join-Path $ModelDir $name
        $state[$name] = if ([IO.File]::Exists($path)) {
            $hash = [Security.Cryptography.SHA256]::HashData([IO.File]::ReadAllBytes($path))
            [Convert]::ToBase64String($hash) + '@' + [IO.File]::GetLastWriteTimeUtc($path).Ticks
        } else { '' }
    }
    $state | ConvertTo-Json -Compress
}

function Assert-Equal($Actual, $Expected, [string]$What) {
    if ($Actual -cne $Expected) { throw "$What`: expected <$Expected>, got <$Actual>" }
}

function Format-Content([byte[]]$Bytes) {
    # The size and the start of a file. A wrong file can be a model of many megabytes.
    $start = [Text.Encoding]::ASCII.GetString($Bytes, 0, [Math]::Min($Bytes.Length, 48)) -replace '[^\x20-\x7e]', '.'
    "$($Bytes.Length) bytes <$start>"
}

function Assert-Content([string]$ModelDir, [string]$Name, $Expected) {
    if ($Expected -is [string]) { $Expected = [Text.Encoding]::UTF8.GetBytes($Expected) }
    $actual = [IO.File]::ReadAllBytes((Join-Path $ModelDir $Name))
    if ([Convert]::ToBase64String($actual) -cne [Convert]::ToBase64String($Expected)) {
        throw "$Name`: expected $(Format-Content $Expected), got $(Format-Content $actual)"
    }
}

New-Item -ItemType Directory -Path $work | Out-Null
try {
    $withSet = @{
        'miwake-ocr-ja.mwk' = 'recognition, first release'
        'miwake-det-db-small.mwk' = 'detector, first release'
        'OCR-DEFAULT-SET.txt' = $releasedSet
    }
    $first = New-Release 'first' $withSet
    $next = $withSet.Clone()
    $next['miwake-ocr-ja.mwk'] = 'recognition, next release'
    $next['miwake-det-db-small.mwk'] = 'detector, next release'
    # Versioned downloads must still be installed with the names from the default set.
    $versioned = @{
        'miwake-ocr-ja-27.1.100.mwk' = $next['miwake-ocr-ja.mwk']
        'miwake-det-db-small-27.1.100.mwk' = $next['miwake-det-db-small.mwk']
        'OCR-DEFAULT-SET-27.1.100.txt' = $releasedSet
    }
    $second = New-Release 'v27.1.100' $versioned
    $secondDir = Join-Path $work 'v27.1.100'
    Rename-Item -LiteralPath (Join-Path $secondDir 'SHA256SUMS') -NewName 'SHA256SUMS-27.1.100.txt'
    $broken = New-Release 'broken detector' $next @{ 'miwake-det-db-small.mwk' = 'another detector' }
    $withoutSet = $withSet.Clone()
    $withoutSet.Remove('OCR-DEFAULT-SET.txt')
    $old = New-Release 'without a set' $withoutSet
    $other = $withSet.Clone()
    $other['OCR-DEFAULT-SET.txt'] = "format = 1`nrecognition = miwake-ocr-ja.mwk`ndetector = miwake-det-db-medium.mwk`n"
    $otherSet = New-Release 'another set' $other

    if ($Installer -eq 'sh') {
        $savedHome = $env:HOME
        $savedDataHome = $env:XDG_DATA_HOME
        try {
            foreach ($setting in 'unset', 'relative', 'absolute') {
                $env:HOME = Join-Path $work "home $setting"
                switch ($setting) {
                    'unset' { Remove-Item Env:XDG_DATA_HOME -ErrorAction Ignore }
                    'relative' { $env:XDG_DATA_HOME = 'relative data' }
                    'absolute' {
                        # Git for Windows の sh でも / で始まるパスを渡す。
                        $env:XDG_DATA_HOME = & $Shell -c 'printf "%s" "$HOME/xdg data"'
                    }
                }
                $data = if ($IsMacOS) { 'Library/Application Support' } elseif ($setting -eq 'absolute') { 'xdg data' } else { '.local/share' }
                $defaultModels = Join-Path $env:HOME "$data/miwake/models"
                Assert-Equal (Invoke-Installer $first) 0 "install with XDG_DATA_HOME $setting"
                Assert-Content $defaultModels 'miwake-ocr-ja.mwk' 'recognition, first release'
                Assert-Content $defaultModels 'miwake-det-db-small.mwk' 'detector, first release'
                Assert-Content $defaultModels 'miwake-ocr-default.txt' $releasedSet
            }
        } finally {
            $env:HOME = $savedHome
            $env:XDG_DATA_HOME = $savedDataHome
        }
    }

    # A release with a set installs the selected recognition model, the detector and the set.
    $models = Join-Path $work 'model directory'
    New-Item -ItemType Directory -Path $models | Out-Null
    Assert-Equal (Invoke-Installer $first $models) 0 'install'
    Assert-Content $models 'miwake-ocr-ja.mwk' 'recognition, first release'
    Assert-Content $models 'miwake-det-db-small.mwk' 'detector, first release'
    Assert-Content $models 'miwake-ocr-default.txt' $releasedSet
    # Installing the same release again replaces nothing.
    $installed = Get-State $models
    Assert-Equal (Invoke-Installer $first $models) 0 'install again'
    Assert-Equal (Get-State $models) $installed 'the files after installing again'
    # A failed checksum leaves the installed models intact.
    if ((Invoke-Installer $broken $models) -eq 0) { throw 'a detector with another checksum was installed' }
    Assert-Equal (Get-State $models) $installed 'the files after a failed check'
    # So does a set that names files this installer does not install.
    if ((Invoke-Installer $otherSet $models) -eq 0) { throw 'a set of another installer was installed' }
    Assert-Equal (Get-State $models) $installed 'the files after a set of another installer'
    # A release without a set is not installed over a directory that has one.
    if ((Invoke-Installer $old $models) -eq 0) { throw 'a release without a set replaced a directory with a set' }
    Assert-Equal (Get-State $models) $installed 'the files after a release without a set'

    if ($Installer -eq 'bat') {
        # A file that cannot be replaced puts the files that were already replaced back.
        $lock = [IO.File]::Open((Join-Path $models 'miwake-det-db-small.mwk'), 'Open', 'Read', 'Read')
        try {
            if ((Invoke-Installer $second $models) -eq 0) { throw 'a locked detector was replaced' }
        } finally { $lock.Dispose() }
        Assert-Equal (Get-State $models) $installed 'the files after a failed replacement'
    }
    # Updating the release installs the new model files.
    Assert-Equal (Invoke-Installer $second $models) 0 'install the next release'
    Assert-Content $models 'miwake-ocr-ja.mwk' 'recognition, next release'
    Assert-Content $models 'miwake-det-db-small.mwk' 'detector, next release'
    $all = (Get-State $models | ConvertFrom-Json).all
    Assert-Equal $all 'miwake-det-db-small.mwk,miwake-ocr-default.txt,miwake-ocr-ja.mwk' 'the files of the directory'

    Write-Host 'The installer passed.'
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}
