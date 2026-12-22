param(
    [string]$Version = "4.1.0"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$PkgName = "MangaTextSR-v$Version-win64"
$DistDir = Join-Path $Root "dist"
$StageDir = Join-Path $DistDir $PkgName
$ZipPath = Join-Path $DistDir "$PkgName.zip"

if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
New-Item -ItemType Directory -Force -Path (Join-Path $StageDir "models") | Out-Null

# 拷贝主程序（桌面 GUI + CLI）
Copy-Item (Join-Path $Root "target\release\MangaTextSR.exe") $StageDir -Force
Copy-Item (Join-Path $Root "target\release\mangatextsr-cli.exe") $StageDir -Force

# 拷贝 DirectML.dll（解引用符号链接拷贝真实文件）
$DmlLink = Get-Item (Join-Path $Root "target\release\DirectML.dll")
$DmlReal = if ($DmlLink.Target) { $DmlLink.Target[0] } else { $DmlLink.FullName }
Copy-Item $DmlReal (Join-Path $StageDir "DirectML.dll") -Force

# 拷贝全部 ONNX 模型与校验清单
Copy-Item (Join-Path $Root "models\*.onnx") (Join-Path $StageDir "models") -Force
Copy-Item (Join-Path $Root "models\manifest.json") (Join-Path $StageDir "models") -Force
Copy-Item (Join-Path $Root "LICENSE") $StageDir -Force

# 生成绿色包快速使用说明
@"
MangaTextSR v$Version (Windows x64 绿色免安装版 · 纯 Rust 原生 GPU 加速)
==========================================================================

【快速上手】
1. 完整解压本压缩包到任意目录（不要在压缩包内直接运行）。
2. 双击 MangaTextSR.exe 打开桌面窗口。
3. 把漫画文件（KFX / EPUB / MOBI / AZW3 / CBZ / ZIP）或散图文件夹 / 书库目录直接拖进窗口。
4. 可随时点击任一书目的「预览对比」，即时试跑单页 1:1 滑块对比原图 vs 增强 / 无损 PNG vs WebP Q90 体积与画质。
5. 选择画质档位，点击「开始增强」即可。默认输出到原书同级 CBZ 文件夹，原书只读绝不修改。

【无需 Python · 全显卡通用】
- 本版本为 100% 原生 Rust + ONNX Runtime (DirectML)，零 Python、免联网下载。
- 支持 NVIDIA / AMD / Intel 各类 DirectX 12 显卡，无独立显卡自动回退 CPU。

【命令行工具】
- 自检模型与显卡：mangatextsr-cli.exe --verify-runtime
- 查看全部参数：  mangatextsr-cli.exe --help

【项目主页与反馈】
https://github.com/chihayarikki-ship-it/MangaTextSR
"@ | Set-Content -Encoding UTF8 (Join-Path $StageDir "快速使用说明.txt")

Write-Host "=== 打包目录文件清单 ==="
Get-ChildItem $StageDir -Recurse -File | Select-Object @{Name='File';Expression={$_.FullName.Substring($StageDir.Length+1)}}, @{Name='MB';Expression={[math]::Round($_.Length/1MB,2)}} | Format-Table -AutoSize

# 离线独立运行自检（验证脱离 cargo target 目录后可独立运行）
Write-Host "=== 独立解包目录自检 ==="
& (Join-Path $StageDir "mangatextsr-cli.exe") --verify-runtime
if ($LASTEXITCODE -ne 0) {
    throw "独立目录自检失败！"
}

# 生成标准 .zip 压缩包
Write-Host "=== 正在压缩 $ZipPath ==="
Compress-Archive -Path $StageDir -DestinationPath $ZipPath -CompressionLevel Optimal -Force

$ZipInfo = Get-Item $ZipPath
$ZipHash = (Get-FileHash $ZipPath -Algorithm SHA256).Hash.ToLower()
Write-Host ("打包完成：{0} ({1:N2} MB)" -f $ZipPath, ($ZipInfo.Length / 1MB))
Write-Host ("SHA-256：{0}" -f $ZipHash)
