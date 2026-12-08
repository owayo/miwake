@echo off
setlocal DisableDelayedExpansion
powershell.exe -NoLogo -NoProfile -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "$name = 'miwake-ocr-ja.mwk'; $base = 'https://github.com/owayo/miwake/releases/latest/download';" ^
  "$dir = $env:MIWAKE_MODEL_DIR; if ($null -eq $dir) { $dir = Join-Path $env:LOCALAPPDATA 'miwake\models' };" ^
  "$dir = [IO.Directory]::CreateDirectory($dir).FullName; $dest = Join-Path $dir 'miwake-ocr-ja-current.mwk';" ^
  "$stage = Join-Path $dir ([guid]::NewGuid().ToString('N') + '.tmp'); $backup = $stage + '.bak';" ^
  "function Read-Checksum($path) { $stream = [IO.File]::OpenRead($path); $sha = [Security.Cryptography.SHA256]::Create(); try { [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') } finally { $sha.Dispose(); $stream.Dispose() } };" ^
  "function Expected($file) { $pattern = '^([a-fA-F0-9]{64})  ' + [regex]::Escape($file) + '$'; $lines = @($sums -match $pattern); if ($lines.Count -ne 1) { throw ('Expected one checksum for ' + $file) }; [regex]::Match($lines[0], $pattern).Groups[1].Value };" ^
  "try {" ^
  "  $sums = @(curl.exe -fsSL --retry 3 --connect-timeout 20 ($base + '/SHA256SUMS')); if ($LASTEXITCODE) { throw 'Cannot download SHA256SUMS' };" ^
  "  switch ($env:MIWAKE_OCR_MODEL) { 'v5' { } 'v6' { $name = 'miwake-ocr-ja-v6.mwk' } default {" ^
  "    if ($env:MIWAKE_OCR_MODEL -and $env:MIWAKE_OCR_MODEL -ne 'default') { throw 'MIWAKE_OCR_MODEL must be default, v5 or v6' };" ^
  "    if ($sums -match '  OCR-DEFAULT\.txt$') { $hash = Expected 'OCR-DEFAULT.txt'; curl.exe -fsSL --retry 3 --connect-timeout 20 --output $stage ($base + '/OCR-DEFAULT.txt'); if ($LASTEXITCODE -or (Read-Checksum $stage) -ne $hash) { throw 'Invalid default model checksum' }; $name = [IO.File]::ReadAllText($stage).TrimEnd([char]13,[char]10) } } };" ^
  "  if ($name -cnotin @('miwake-ocr-ja.mwk','miwake-ocr-ja-v6.mwk')) { throw 'Unknown default OCR model' };" ^
  "  function Install-Model($name, $dest) { $want = Expected $name;" ^
  "  if ([IO.File]::Exists($dest) -and (Read-Checksum $dest) -eq $want) { Write-Host ('Already installed: ' + $dest); return };" ^
  "  curl.exe -fsSL --retry 3 --connect-timeout 20 --output $stage ($base + '/' + $name); if ($LASTEXITCODE) { throw 'Cannot download the OCR model' };" ^
  "  if ((Read-Checksum $stage) -ne $want) { throw 'OCR model SHA-256 mismatch' };" ^
  "  if ([IO.File]::Exists($dest)) { [IO.File]::Replace($stage, $dest, $backup) } else { [IO.File]::Move($stage, $dest) };" ^
  "  Write-Host ('Installed: ' + $dest); [IO.File]::Delete($backup) };" ^
  "  Install-Model $name $dest; $detector = 'miwake-det-db-small.mwk'; if ($sums -match '  miwake-det-db-small\.mwk$') { Install-Model $detector (Join-Path $dir $detector) };" ^
  "} finally { [IO.File]::Delete($stage); [IO.File]::Delete($backup) }"
exit /b %errorlevel%
