@echo off
rem Install the OCR models of a miwake release and its default set (recognition model, line
rem detector and detector scale) into the model directory.
rem
rem   MIWAKE_MODEL_DIR        model directory (default: miwake\models under LOCALAPPDATA)
rem   MIWAKE_OCR_MODEL        recognition model: default, v5 or v6
rem   MIWAKE_OCR_RELEASE_URL  where the release files are (default: the latest release)
rem
rem Everything is downloaded and checked against SHA256SUMS before a file of the directory is
rem replaced. If a replacement fails, the files that were already replaced are put back.
setlocal DisableDelayedExpansion
powershell.exe -NoLogo -NoProfile -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "$base = $env:MIWAKE_OCR_RELEASE_URL; if (-not $base) { $base = 'https://github.com/owayo/miwake/releases/latest/download' };" ^
  "$dir = $env:MIWAKE_MODEL_DIR; if ($null -eq $dir) { $dir = Join-Path $env:LOCALAPPDATA 'miwake\models' };" ^
  "$dir = [IO.Directory]::CreateDirectory($dir).FullName;" ^
  "$selected = 'miwake-ocr-ja-current.mwk'; $detector = 'miwake-det-db-small.mwk'; $setAsset = 'OCR-DEFAULT-SET.txt'; $setFile = 'miwake-ocr-default.txt';" ^
  "$stage = [IO.Directory]::CreateDirectory((Join-Path $dir ([guid]::NewGuid().ToString('N') + '.tmp'))).FullName; $global:placed = @();" ^
  "function Read-Checksum($path) { $stream = [IO.File]::OpenRead($path); $sha = [Security.Cryptography.SHA256]::Create(); try { [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') } finally { $sha.Dispose(); $stream.Dispose() } };" ^
  "function Get-Listed($file) { @($sums -match ('  ' + [regex]::Escape($file) + '$')).Count -gt 0 };" ^
  "function Get-Expected($file) { $pattern = '^([a-fA-F0-9]{64})  ' + [regex]::Escape($file) + '$'; $lines = @($sums -match $pattern); if ($lines.Count -ne 1) { throw ('Expected one checksum for ' + $file) }; [regex]::Match($lines[0], $pattern).Groups[1].Value };" ^
  "function Get-Asset($asset, $to) { curl.exe -fsSL --retry 3 --connect-timeout 20 --output $to ($base + '/' + $asset); if ($LASTEXITCODE) { throw ('Cannot download ' + $asset) } };" ^
  "function Read-Marker($asset) { $want = Get-Expected $asset; $path = Join-Path $stage $asset; Get-Asset $asset $path; if ((Read-Checksum $path) -ne $want) { throw ('SHA-256 mismatch for ' + $asset) }; [IO.File]::ReadAllText($path).TrimEnd([char]13,[char]10) };" ^
  "function Get-Staged($asset, $name) { $want = Get-Expected $asset; $dest = Join-Path $dir $name;" ^
  "  if ([IO.File]::Exists($dest) -and (Read-Checksum $dest) -eq $want) { return };" ^
  "  if ([IO.Directory]::Exists($dest)) { throw ($dest + ' is a directory') };" ^
  "  $new = Join-Path $stage ('new-' + $name); Get-Asset $asset $new; if ((Read-Checksum $new) -ne $want) { throw ('SHA-256 mismatch for ' + $asset) } };" ^
  "function Get-SetValue($key) { foreach ($line in $setLines) { if ($line -match ('^\s*' + $key + '\s*=\s*(.*?)\s*$')) { return $Matches[1] } }; '' };" ^
  "function Set-Installed($name) { $new = Join-Path $stage ('new-' + $name); $dest = Join-Path $dir $name;" ^
  "  if (-not [IO.File]::Exists($new)) { Write-Host ('Already installed: ' + $dest); return };" ^
  "  if ([IO.File]::Exists($dest)) { [IO.File]::Move($dest, (Join-Path $stage ('old-' + $name))) }; $global:placed += $name;" ^
  "  [IO.File]::Move($new, $dest); Write-Host ('Installed: ' + $dest) };" ^
  "try {" ^
  "  $sums = @(curl.exe -fsSL --retry 3 --connect-timeout 20 ($base + '/SHA256SUMS')); if ($LASTEXITCODE) { throw 'Cannot download SHA256SUMS' };" ^
  "  $name = 'miwake-ocr-ja.mwk';" ^
  "  $requested = $env:MIWAKE_OCR_MODEL; if (-not $requested) { $requested = 'default' };" ^
  "  if ($requested -notin @('default','v5','v6')) { throw 'MIWAKE_OCR_MODEL must be default, v5 or v6' };" ^
  "  if ($requested -ne 'default' -and (Get-Listed 'OCR-MODEL-FAMILY.txt')) { $family = Read-Marker 'OCR-MODEL-FAMILY.txt'; if ($requested -ne $family) { throw ('This release contains ' + $family + '. Select a release with ' + $requested + ' using MIWAKE_OCR_RELEASE_URL.') }; $requested = 'default' };" ^
  "  switch ($requested) { 'v6' { $name = 'miwake-ocr-ja-v6.mwk' } 'default' { if (Get-Listed 'OCR-DEFAULT.txt') { $name = Read-Marker 'OCR-DEFAULT.txt' } } };" ^
  "  if ($name -cnotin @('miwake-ocr-ja.mwk','miwake-ocr-ja-v6.mwk')) { throw 'Unknown default OCR model' };" ^
  "  if (-not (Get-Listed $name)) { throw ('This release does not include ' + $name + '. Select a release that includes it with MIWAKE_OCR_RELEASE_URL.') };" ^
  "  $withDetector = Get-Listed $detector; $withSet = Get-Listed $setAsset;" ^
  "  if ($withSet) {" ^
  "    $setSum = Get-Expected $setAsset; $newSet = Join-Path $stage ('new-' + $setFile); Get-Asset $setAsset $newSet;" ^
  "    if ((Read-Checksum $newSet) -ne $setSum) { throw ('SHA-256 mismatch for ' + $setAsset) };" ^
  "    $setLines = [IO.File]::ReadAllLines($newSet); $setRecognition = Get-SetValue 'recognition'; $setDetector = Get-SetValue 'detector';" ^
  "    if ($setRecognition -cne $selected -or ($setDetector -and $setDetector -cne $detector)) { throw 'This installer cannot install the default OCR set of this release. Get the current installer.' };" ^
  "    if ($setDetector -and -not $withDetector) { throw ('The default OCR set of this release names ' + $detector + ', but the release does not have it') };" ^
  "    $oldSet = Join-Path $dir $setFile; if ([IO.File]::Exists($oldSet) -and (Read-Checksum $oldSet) -eq $setSum) { [IO.File]::Delete($newSet) };" ^
  "    if ([IO.Directory]::Exists($oldSet)) { throw ($oldSet + ' is a directory') }" ^
  "  } elseif (Test-Path -LiteralPath (Join-Path $dir $setFile)) { throw ($dir + ' has a default OCR set (' + $setFile + '), but this release has none. Install into another directory (MIWAKE_MODEL_DIR), or remove ' + $setFile + ' first.') };" ^
  "  Get-Staged $name $selected; if ($withDetector) { Get-Staged $detector $detector };" ^
  "  Set-Installed $selected; if ($withDetector) { Set-Installed $detector }; if ($withSet) { Set-Installed $setFile }" ^
  "} catch {" ^
  "  foreach ($name in @($selected, $detector, $setFile)) { $old = Join-Path $stage ('old-' + $name); $dest = Join-Path $dir $name;" ^
  "    if ([IO.File]::Exists($old)) { [IO.File]::Delete($dest); [IO.File]::Move($old, $dest) } elseif ($placed -ccontains $name) { [IO.File]::Delete($dest) } };" ^
  "  throw" ^
  "} finally { [IO.Directory]::Delete($stage, $true) }"
exit /b %errorlevel%
