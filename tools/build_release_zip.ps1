# KFX漫画增强工具 —— 打包 GitHub Release 单文件成品 .zip
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$pyExe = Join-Path $root 'runtime\python\python.exe'
$runner = if (Test-Path -LiteralPath $pyExe) { $pyExe } else { 'python' }
& $runner -B -X utf8 (Join-Path $PSScriptRoot 'build_release_zip.py') @args
exit $LASTEXITCODE
