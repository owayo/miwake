# Exercise the model installers against fixed releases served from file:// URLs.
#
#   pwsh .github/scripts/test_model_installers.ps1 [-Installer bat|sh] [-Shell sh]
#
# The releases are directories with stand-in model files, SHA256SUMS, OCR-DEFAULT.txt and, for
# releases that have one, the default OCR set of this repository. The installers only compare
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
$names = 'miwake-ocr-ja-current.mwk', 'miwake-det-db-small.mwk', 'miwake-ocr-default.txt'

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

function Invoke-Installer([string]$Release, [string]$ModelDir, [string]$Model = '') {
    # Without a release URL the installers download the latest release.
    if ($Release -notlike 'file:///*') { throw "Not a fixed release: <$Release>" }
    $env:MIWAKE_OCR_RELEASE_URL = $Release
    $env:MIWAKE_MODEL_DIR = $ModelDir
    $env:MIWAKE_OCR_MODEL = $Model
    try {
        Push-Location $root
        if ($Installer -eq 'bat') { & (Join-Path $root 'install_ocr_model.bat') 2>&1 | Out-Host } else { & $Shell ./install_ocr_model.sh 2>&1 | Out-Host }
        $LASTEXITCODE
    } finally {
        Pop-Location
        # An empty value removes the variable in some versions of PowerShell.
        Remove-Item Env:MIWAKE_OCR_RELEASE_URL, Env:MIWAKE_MODEL_DIR, Env:MIWAKE_OCR_MODEL -ErrorAction Ignore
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
        'miwake-ocr-ja.mwk' = 'recognition v5, first release'; 'miwake-ocr-ja-v6.mwk' = 'recognition v6, first release'
        'miwake-det-db-small.mwk' = 'detector, first release'; 'OCR-DEFAULT.txt' = "miwake-ocr-ja-v6.mwk`n"
        'OCR-DEFAULT-SET.txt' = $releasedSet
    }
    $first = New-Release 'first' $withSet
    $next = $withSet.Clone()
    $next.Remove('miwake-ocr-ja-v6.mwk')
    $next['miwake-ocr-ja.mwk'] = 'recognition v6, next release'
    $next['OCR-DEFAULT.txt'] = "miwake-ocr-ja.mwk`n"
    $next['OCR-MODEL-FAMILY.txt'] = "v6`n"
    $next['miwake-det-db-small.mwk'] = 'detector, next release'
    $second = New-Release 'second' $next
    $brokenFamily = New-Release 'broken family' $next @{ 'OCR-MODEL-FAMILY.txt' = "v5`n" }
    $broken = New-Release 'broken detector' $next @{ 'miwake-det-db-small.mwk' = 'another detector' }
    $withoutSet = $withSet.Clone()
    $withoutSet.Remove('OCR-DEFAULT-SET.txt')
    $old = New-Release 'without a set' $withoutSet
    $other = $withSet.Clone()
    $other['OCR-DEFAULT-SET.txt'] = "format = 1`nrecognition = miwake-ocr-ja-current.mwk`ndetector = miwake-det-db-medium.mwk`n"
    $otherSet = New-Release 'another set' $other

    # A release with a set installs the selected recognition model, the detector and the set.
    $models = Join-Path $work 'model directory'
    New-Item -ItemType Directory -Path $models | Out-Null
    [IO.File]::WriteAllText((Join-Path $models 'miwake-ocr-ja.mwk'), 'legacy model')
    Assert-Equal (Invoke-Installer $first $models) 0 'install'
    Assert-Content $models 'miwake-ocr-ja-current.mwk' 'recognition v6, first release'
    Assert-Content $models 'miwake-det-db-small.mwk' 'detector, first release'
    Assert-Content $models 'miwake-ocr-default.txt' $releasedSet
    Assert-Content $models 'miwake-ocr-ja.mwk' 'legacy model'
    # Installing the same release again replaces nothing.
    $installed = Get-State $models
    Assert-Equal (Invoke-Installer $first $models) 0 'install again'
    Assert-Equal (Get-State $models) $installed 'the files after installing again'
    # MIWAKE_OCR_MODEL selects the recognition model. The set stays the same.
    Assert-Equal (Invoke-Installer $first $models 'v5') 0 'install v5'
    Assert-Content $models 'miwake-ocr-ja-current.mwk' 'recognition v5, first release'
    Assert-Content $models 'miwake-ocr-default.txt' $releasedSet
    Assert-Equal (Invoke-Installer $first $models 'v6') 0 'install v6'

    # A file that fails its check stops the installation before anything is replaced.
    $installed = Get-State $models
    if ((Invoke-Installer $second $models 'v5') -eq 0) { throw 'installed v5 from a release with only v6' }
    Assert-Equal (Get-State $models) $installed 'the files after selecting an unavailable recognizer'
    if ((Invoke-Installer $brokenFamily $models 'v6') -eq 0) { throw 'accepted the wrong model family checksum' }
    Assert-Equal (Get-State $models) $installed 'the files after a failed family check'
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
    # The next release replaces all three, and leaves no other file behind.
    Assert-Equal (Invoke-Installer $second $models) 0 'install the next release'
    Assert-Content $models 'miwake-ocr-ja-current.mwk' 'recognition v6, next release'
    $installed = Get-State $models
    Assert-Equal (Invoke-Installer $second $models 'v6') 0 'select v6 under the stable name'
    Assert-Equal (Get-State $models) $installed 'the files after selecting the installed recognizer'
    Assert-Content $models 'miwake-det-db-small.mwk' 'detector, next release'
    $all = (Get-State $models | ConvertFrom-Json).all
    Assert-Equal $all 'miwake-det-db-small.mwk,miwake-ocr-default.txt,miwake-ocr-ja-current.mwk,miwake-ocr-ja.mwk' 'the files of the directory'

    # A release without a set installs the models and writes no set.
    $plain = Join-Path $work 'directory without a set'
    Assert-Equal (Invoke-Installer $old $plain) 0 'install a release without a set'
    Assert-Content $plain 'miwake-ocr-ja-current.mwk' 'recognition v6, first release'
    Assert-Content $plain 'miwake-det-db-small.mwk' 'detector, first release'
    $all = (Get-State $plain | ConvertFrom-Json).all
    Assert-Equal $all 'miwake-det-db-small.mwk,miwake-ocr-ja-current.mwk' 'the files without a set'
    Write-Host 'The installer passed.'
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}
