$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$driveArgs = $args
Push-Location $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (!(Test-Path $python)) {
        if (Get-Command py -ErrorAction SilentlyContinue) { & py -3 -m venv .venv }
        else { & python -m venv .venv }
        if ($LASTEXITCODE -ne 0) { throw 'Install 64-bit CPython 3.11+ with venv.' }
    }
    & $python -c "import sys,struct; sys.exit(0 if sys.version_info >= (3,11) and struct.calcsize('P') == 8 else 1)"
    if ($LASTEXITCODE -ne 0) { throw '64-bit Python 3.11+ required.' }
    # The CPU and DirectML wheels both own the onnxruntime Python module.
    # Install RapidOCR against the existing DirectML wheel and its CPU provider.
    $packages = Get-Content requirements.txt | Where-Object { $_ -match '^\w' }
    $runtimePackages = $packages | Where-Object { $_ -notmatch '^(rapidocr-onnxruntime|vgamepad)==' }
    $ocrPackage = $packages | Where-Object { $_ -match '^rapidocr-onnxruntime==' }
    & $python -m pip install --only-binary=:all: @runtimePackages
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    & $python -m pip install --only-binary=:all: --no-deps $ocrPackage
    if ($LASTEXITCODE -ne 0) { throw 'RapidOCR installation failed.' }
    $previousSkip = $env:VGAMEPAD_SKIP_VIGEMBUS_INSTALL
    try {
        $env:VGAMEPAD_SKIP_VIGEMBUS_INSTALL = 'true'
        $padPackage = $packages | Where-Object { $_ -match '^vgamepad==' }
        & $python -m pip install $padPackage
        if ($LASTEXITCODE -ne 0) { Write-Warning 'vgamepad unavailable: analog mode will refuse to drive. No automatic keyboard fallback.' }
    } finally { $env:VGAMEPAD_SKIP_VIGEMBUS_INSTALL = $previousSkip }
    New-Item models -ItemType Directory -Force | Out-Null
    $models = @(
        @('yolov8n.onnx','https://huggingface.co/webml/yolov8n/resolve/85bc8d7ab30d4065a41909d756c42819b67b4388/onnx/yolov8n.onnx','190ba5f1e61411a001683e349d6b2cdb0804c0dc67a5e34cd8ff6fd00ee54b4d'),
        @('twinlitenet.onnx','https://raw.githubusercontent.com/harrylal/TwinLiteNet-onnxruntime/d3fa3d453f31094d6f991d43efb41142204cb873/models/best.onnx','f505b56bd7c9e4e38b2928373aa4daa191a9a398e07e1fb340024b9ce84d4285'),
        @('segformer_b0_cityscapes.onnx','https://huggingface.co/Xenova/segformer-b0-finetuned-cityscapes-512-1024/resolve/498e4add74041c22a9908388f600d836d57f06ea/onnx/model.onnx','ffd5ceb33f7c7a969bc69d3ad7ab06017de15c42085e7ed10be8ed8d23b10fec')
    )
    foreach ($entry in $models) {
        $dest = Join-Path 'models' $entry[0]
        if ((Test-Path $dest) -and (Get-FileHash $dest).Hash -eq $entry[2]) { continue }
        $tmp = "$dest.$([guid]::NewGuid()).part"
        try {
            Invoke-WebRequest -UseBasicParsing $entry[1] -OutFile $tmp
            if ((Get-FileHash $tmp).Hash -ne $entry[2]) { throw "SHA-256 mismatch for $dest" }
            Move-Item -LiteralPath $tmp -Destination $dest -Force
        } finally { if (Test-Path $tmp) { Remove-Item -LiteralPath $tmp } }
    }
    & $python -u -m src.main_drive @driveArgs
    if ($LASTEXITCODE -ne 0) { throw "Driver exited with code $LASTEXITCODE" }
} finally { Pop-Location }
