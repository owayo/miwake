@echo off
rem Install the OCR models of a miwake release and its default set (recognition model, line
rem detector and detector scale) into the model directory.
rem
rem   MIWAKE_MODEL_DIR        model directory (default: miwake\models under LOCALAPPDATA)
rem   MIWAKE_OCR_RELEASE_URL  where the release files are (default: the latest release)
rem
rem Everything is downloaded and checked against SHA256SUMS before a file of the directory is
rem replaced. If a replacement fails, the files that were already replaced are put back.
setlocal DisableDelayedExpansion
powershell.exe -NoLogo -NoProfile -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "$base = $env:MIWAKE_OCR_RELEASE_URL; if (-not $base) {" ^
  "  $latest = curl.exe -fsSIL --retry 3 --connect-timeout 20 -o NUL -w '%%{url_effective}' https://github.com/owayo/miwake/releases/latest; if ($LASTEXITCODE) { throw 'Cannot resolve the latest release' };" ^
  "  $base = 'https://github.com/owayo/miwake/releases/download/' + ($latest -split '/')[-1] }; $base = $base.TrimEnd('/');" ^
  "$dir = $env:MIWAKE_MODEL_DIR; if ($null -eq $dir) { $dir = Join-Path $env:LOCALAPPDATA 'miwake\models' };" ^
  "$dir = [IO.Directory]::CreateDirectory($dir).FullName;" ^
  "$recognition = 'miwake-ocr-ja.mwk'; $detector = 'miwake-det-db-small.mwk'; $setAsset = 'OCR-DEFAULT-SET.txt'; $setFile = 'miwake-ocr-default.txt';" ^
  "$stage = [IO.Directory]::CreateDirectory((Join-Path $dir ([guid]::NewGuid().ToString('N') + '.tmp'))).FullName; $global:placed = @();" ^
  "function Read-Checksum($path) { $stream = [IO.File]::OpenRead($path); $sha = [Security.Cryptography.SHA256]::Create(); try { [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') } finally { $sha.Dispose(); $stream.Dispose() } };" ^
  "function Get-Expected($file) { $pattern = '^([a-fA-F0-9]{64})  ' + [regex]::Escape($file) + '$'; $lines = @($sums -match $pattern); if ($lines.Count -ne 1) { throw ('Expected one checksum for ' + $file) }; [regex]::Match($lines[0], $pattern).Groups[1].Value };" ^
  "function Get-Asset($asset, $to) { curl.exe -fsSL --retry 3 --connect-timeout 20 --output $to ($base + '/' + $asset); if ($LASTEXITCODE) { throw ('Cannot download ' + $asset) } };" ^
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
  "  $suffix = ''; if ($base -cmatch '/v([0-9]+\.[0-9]+\.[0-9]+)$') { $version = $Matches[1];" ^
  "    $sums = @(curl.exe -fsSL --retry 3 --connect-timeout 20 ($base + '/SHA256SUMS-' + $version + '.txt')); if ($LASTEXITCODE -eq 0) { $suffix = '-' + $version } };" ^
  "  if (-not $suffix) { $sums = @(curl.exe -fsSL --retry 3 --connect-timeout 20 ($base + '/SHA256SUMS')); if ($LASTEXITCODE) { throw 'Cannot download SHA256SUMS' } };" ^
  "  Get-Staged ($setAsset.Replace('.txt', $suffix + '.txt')) $setFile; $config = Join-Path $stage ('new-' + $setFile); if (-not [IO.File]::Exists($config)) { $config = Join-Path $dir $setFile };" ^
  "  $setLines = [IO.File]::ReadAllLines($config); if ((Get-SetValue 'recognition') -cne $recognition -or (Get-SetValue 'detector') -cne $detector) { throw 'This installer requires a release with miwake-ocr-ja.mwk and miwake-det-db-small.mwk in its default set.' };" ^
  "  foreach ($name in @($recognition, $detector)) { Get-Staged ($name.Replace('.mwk', $suffix + '.mwk')) $name };" ^
  "  Set-Installed $recognition; Set-Installed $detector; Set-Installed $setFile;" ^
  "} catch {" ^
  "  foreach ($name in @($recognition, $detector, $setFile)) { $old = Join-Path $stage ('old-' + $name); $dest = Join-Path $dir $name;" ^
  "    if ([IO.File]::Exists($old)) { [IO.File]::Delete($dest); [IO.File]::Move($old, $dest) } elseif ($placed -ccontains $name) { [IO.File]::Delete($dest) } };" ^
  "  throw" ^
  "} finally { [IO.Directory]::Delete($stage, $true) }"
exit /b %errorlevel%
