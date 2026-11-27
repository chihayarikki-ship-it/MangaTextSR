# KFX漫画增强工具 —— 编译单入口启动器
#
# 用法（任意目录）：
#   powershell -ExecutionPolicy Bypass -File tools\build_launcher.ps1
#
# 产物：<工程根>\KFX漫画增强工具.exe
# 说明：用 .NET Framework 4.x 自带的 csc.exe 编译，不下载任何 SDK；
#       /target:winexe 保证双击不弹黑框，/codepage:65001 保证源码里的中文
#       提示不被系统 GBK 代码页读坏。

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root 'launcher\Program.cs'
$output = Join-Path $root 'KFX漫画增强工具.exe'

if (-not (Test-Path -LiteralPath $source)) {
    Write-Host "[ERROR] 找不到源码：$source" -ForegroundColor Red
    exit 1
}

# 64 位编译器的产物仍是 AnyCPU，32 位系统也能跑；找不到 64 位再退回 32 位目录。
$cscCandidates = @(
    'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe',
    'C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe'
)
$csc = $cscCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $csc) {
    Write-Host "[ERROR] 找不到 .NET Framework 4.x 编译器 csc.exe" -ForegroundColor Red
    Write-Host "        已查找：$($cscCandidates -join '；')"
    exit 1
}

if (Test-Path -LiteralPath $output) {
    try {
        Remove-Item -LiteralPath $output -Force
    } catch {
        Write-Host "[ERROR] 旧 exe 正被占用（可能工具还开着），关掉后再编译：" -ForegroundColor Red
        Write-Host "        $output"
        exit 1
    }
}

Write-Host "编译器 : $csc"
Write-Host "源码   : $source"
Write-Host "产物   : $output"

$cscArgs = @(
    '/nologo'
    '/target:winexe'
    '/optimize+'
    '/platform:anycpu'
    '/codepage:65001'
    '/warn:4'
    ('/out:' + $output)
    $source
)

$compileLog = & $csc $cscArgs 2>&1
$code = $LASTEXITCODE
if ($compileLog) {
    $compileLog | ForEach-Object { Write-Host $_ }
}

if ($code -ne 0 -or -not (Test-Path -LiteralPath $output)) {
    Write-Host "[ERROR] 编译失败，csc 退出码 $code" -ForegroundColor Red
    exit $code
}

$file = Get-Item -LiteralPath $output
$sha = (Get-FileHash -LiteralPath $output -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host ''
Write-Host '编译成功' -ForegroundColor Green
Write-Host ("产物路径 : " + $file.FullName)
Write-Host ("产物大小 : " + $file.Length + " 字节 (" + [math]::Round($file.Length / 1KB, 1) + " KB)")
Write-Host ("SHA-256  : " + $sha)
Write-Host ("修改时间 : " + $file.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss'))
exit 0
