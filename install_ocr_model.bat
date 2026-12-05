@echo off
setlocal DisableDelayedExpansion
powershell.exe -NoLogo -NoProfile -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "$name = 'miwake-ocr-ja.mwk'; $base = 'https://github.com/owayo/miwake/releases/latest/download';" ^
  "$dir = $env:MIWAKE_MODEL_DIR; if ($null -eq $dir) { $dir = Join-Path $env:LOCALAPPDATA 'miwake\models' };" ^
  "$dir = [IO.Directory]::CreateDirectory($dir).FullName; $dest = Join-Path $dir $name;" ^
  "$stage = Join-Path $dir ([guid]::NewGuid().ToString('N') + '.tmp'); $backup = $stage + '.bak';" ^
  "function Read-Checksum($path) { $stream = [IO.File]::OpenRead($path); $sha = [Security.Cryptography.SHA256]::Create(); try { [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') } finally { $sha.Dispose(); $stream.Dispose() } };" ^
  "try {" ^
  "  $sums = @(curl.exe -fsSL --retry 3 --connect-timeout 20 ($base + '/SHA256SUMS')); if ($LASTEXITCODE) { throw 'Cannot download SHA256SUMS' };" ^
  "  $pattern = '^([a-fA-F0-9]{64})  ' + [regex]::Escape($name) + '$'; $lines = @($sums -match $pattern);" ^
  "  if ($lines.Count -ne 1) { throw 'Expected one checksum for the OCR model' }; $want = [regex]::Match($lines[0], $pattern).Groups[1].Value;" ^
  "  if ([IO.File]::Exists($dest) -and (Read-Checksum $dest) -eq $want) { Write-Host ('Already installed: ' + $dest); exit 0 };" ^
  "  curl.exe -fsSL --retry 3 --connect-timeout 20 --output $stage ($base + '/' + $name); if ($LASTEXITCODE) { throw 'Cannot download the OCR model' };" ^
  "  if ((Read-Checksum $stage) -ne $want) { throw 'OCR model SHA-256 mismatch' };" ^
  "  if ([IO.File]::Exists($dest)) { [IO.File]::Replace($stage, $dest, $backup) } else { [IO.File]::Move($stage, $dest) };" ^
  "  Write-Host ('Installed: ' + $dest);" ^
  "} finally { [IO.File]::Delete($stage); [IO.File]::Delete($backup) }"
exit /b %errorlevel%
