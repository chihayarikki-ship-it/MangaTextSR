# KFX漫画增强工具 —— 首次运行自动部署 Python + AI 推理环境
# 由 KFX漫画增强工具.exe 在缺少 runtime\python 时自动调用，无需用户手动操作。
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$root = Split-Path -Parent $PSScriptRoot
$runtimeDir = Join-Path $root 'runtime'
$pyDir = Join-Path $runtimeDir 'python'
$pyExe = Join-Path $pyDir 'python.exe'
$readyMarker = Join-Path $pyDir '.runtime_ready'
$tempDir = Join-Path $env:TEMP ('kfx-manga-setup-' + [guid]::NewGuid().ToString('N').Substring(0, 8))

function Download-WithFallback {
    param(
        [string[]]$Urls,
        [string]$OutFile,
        [string]$Label
    )
    foreach ($url in $Urls) {
        try {
            Write-Host "  正在下载 $Label ：$url" -ForegroundColor Cyan
            $ProgressPreference = 'SilentlyContinue'
            Invoke-WebRequest -Uri $url -OutFile $OutFile -UseBasicParsing -TimeoutSec 180
            if ((Test-Path -LiteralPath $OutFile) -and ((Get-Item -LiteralPath $OutFile).Length -gt 1024)) {
                return
            }
        } catch {
            Write-Host "  源不可用（$($_.Exception.Message)），尝试下一个镜像…" -ForegroundColor Yellow
        }
    }
    throw "下载 $Label 失败，请检查网络连接或代理设置后重试。"
}

function Detect-NvidiaGpu {
    $smi = Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue
    if ($smi) {
        try {
            $out = & $smi.Source --query-gpu=name --format=csv,noheader 2>$null
            if ($LASTEXITCODE -eq 0 -and $out) {
                return ($out | Select-Object -First 1).Trim()
            }
        } catch {}
    }
    try {
        $gpu = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match 'NVIDIA' } | Select-Object -First 1
        if ($gpu) { return $gpu.Name.Trim() }
    } catch {}
    return $null
}

try {
    New-Item -ItemType Directory -Force -Path $tempDir | Out-Null
    New-Item -ItemType Directory -Force -Path $pyDir | Out-Null

    Write-Host '================================================================' -ForegroundColor Green
    Write-Host '  KFX 漫画增强工具 · 首次运行自动配置 AI 运行环境' -ForegroundColor Green
    Write-Host '  工具目录：' $root
    Write-Host '================================================================' -ForegroundColor Green
    Write-Host ''

    # 1. 下载并解压嵌入式 Python 3.12.10
    if (-not (Test-Path -LiteralPath $pyExe)) {
        Write-Host '[1/4] 下载独立 Python 3.12.10（不修改系统环境变量）…' -ForegroundColor Yellow
        $pyZip = Join-Path $tempDir 'python-embed.zip'
        Download-WithFallback -Label 'Python 3.12.10' -OutFile $pyZip -Urls @(
            'https://mirrors.huaweicloud.com/python/3.12.10/python-3.12.10-embed-amd64.zip',
            'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip'
        )
        Write-Host '  正在解压到 runtime\python …'
        Expand-Archive -LiteralPath $pyZip -DestinationPath $pyDir -Force
    } else {
        Write-Host '[1/4] 已存在 runtime\python\python.exe，跳过下载。' -ForegroundColor DarkGray
    }

    # 写入 python312._pth，启用 site-packages 并挂载 ../deps 与 ..
    $pthFile = Join-Path $pyDir 'python312._pth'
    @(
        'python312.zip'
        '.'
        '../deps'
        '..'
        'import site'
    ) | Set-Content -LiteralPath $pthFile -Encoding ASCII

    # 2. 引导安装 pip
    $hasPip = $false
    try {
        & $pyExe -m pip --version 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $hasPip = $true }
    } catch {}

    if (-not $hasPip) {
        Write-Host ''
        Write-Host '[2/4] 初始化 pip 包管理器…' -ForegroundColor Yellow
        $getPip = Join-Path $tempDir 'get-pip.py'
        Download-WithFallback -Label 'get-pip.py' -OutFile $getPip -Urls @(
            'https://bootstrap.pypa.io/get-pip.py',
            'https://mirrors.aliyun.com/pypi/get-pip.py'
        )
        & $pyExe $getPip --no-warn-script-location
        if ($LASTEXITCODE -ne 0) { throw "初始化 pip 失败（退出码 $LASTEXITCODE）。" }
    } else {
        Write-Host '[2/4] pip 已就绪，跳过初始化。' -ForegroundColor DarkGray
    }

    # 3. 检测显卡并安装 PyTorch
    Write-Host ''
    $gpuName = Detect-NvidiaGpu
    $hasTorch = $false
    try {
        & $pyExe -c "import torch" 2>$null
        if ($LASTEXITCODE -eq 0) { $hasTorch = $true }
    } catch {}

    if (-not $hasTorch) {
        if ($gpuName) {
            Write-Host "[3/4] 检测到 NVIDIA 显卡：$gpuName" -ForegroundColor Green
            Write-Host '      正在安装 PyTorch CUDA 12.8 加速版（约 2.5 GB，请耐心等待）…' -ForegroundColor Yellow
            & $pyExe -m pip install --no-warn-script-location torch torchvision --index-url https://download.pytorch.org/whl/cu128
            if ($LASTEXITCODE -ne 0) {
                Write-Host '      cu128 源失败，尝试 cu124 源…' -ForegroundColor Yellow
                & $pyExe -m pip install --no-warn-script-location torch torchvision --index-url https://download.pytorch.org/whl/cu124
            }
        } else {
            Write-Host '[3/4] 未检测到 NVIDIA 显卡，正在安装 PyTorch CPU 版…' -ForegroundColor Yellow
            & $pyExe -m pip install --no-warn-script-location torch torchvision --index-url https://download.pytorch.org/whl/cpu
        }
        if ($LASTEXITCODE -ne 0) { throw "安装 PyTorch 失败（退出码 $LASTEXITCODE）。" }
    } else {
        Write-Host '[3/4] PyTorch 已就绪，跳过安装。' -ForegroundColor DarkGray
    }

    # 4. 安装 GUI 与图像处理核心依赖（优先国内镜像，失败自动回退官方源）
    Write-Host ''
    Write-Host '[4/4] 安装界面与图像处理依赖（PySide6 / OpenCV / Pillow / ONNX Runtime）…' -ForegroundColor Yellow
    $basePkgs = @(
        'PySide6>=6.8.0',
        'onnxruntime==1.19.2',
        'Pillow>=10.4.0',
        'numpy>=1.26.4,<2.0',
        'opencv-python>=4.10.0',
        'PyYAML>=6.0'
    )
    # 若发布包中未携带 runtime\deps，一并补齐纯 Python 依赖
    if (-not (Test-Path -LiteralPath (Join-Path $runtimeDir 'deps\spandrel'))) {
        $basePkgs += @('spandrel>=0.4.2', 'rapidocr-onnxruntime>=1.4.4', 'beautifulsoup4>=4.12.0', 'lxml>=5.2.0')
    }

    & $pyExe -m pip install --no-warn-script-location -i https://pypi.tuna.tsinghua.edu.cn/simple $basePkgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host '  镜像源安装失败，回退 PyPI 官方源重试…' -ForegroundColor Yellow
        & $pyExe -m pip install --no-warn-script-location $basePkgs
    }
    if ($LASTEXITCODE -ne 0) { throw "安装依赖失败（退出码 $LASTEXITCODE）。" }

    # 验证核心模块均可导入
    Write-Host ''
    Write-Host '正在验证运行环境…' -ForegroundColor Cyan
    & $pyExe -c "import torch, PySide6, onnxruntime, PIL, cv2, numpy, spandrel, rapidocr_onnxruntime; print('OK:', torch.__version__, 'CUDA=', torch.cuda.is_available())"
    if ($LASTEXITCODE -ne 0) { throw "运行环境自检失败，部分组件未能正常导入。" }

    Set-Content -LiteralPath $readyMarker -Value (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') -Encoding UTF8
    Write-Host ''
    Write-Host '运行环境安装完成！即将自动打开主界面…' -ForegroundColor Green
    Start-Sleep -Seconds 1
    exit 0
} catch {
    Write-Host ''
    Write-Host "[安装失败] $($_.Exception.Message)" -ForegroundColor Red
    Write-Host '可检查网络连接后，重新双击 KFX漫画增强工具.exe 继续安装（已下载部分会自动跳过）。' -ForegroundColor Yellow
    Write-Host ''
    Read-Host '按回车键关闭窗口'
    exit 1
} finally {
    if (Test-Path -LiteralPath $tempDir) {
        Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
