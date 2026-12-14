# Windows MSVC / GNU Build & Test Script for v265-universal
# Created by RORN (Neeraj Ror)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $RootDir

try {
    Write-Host "==> Running pure-Rust workspace unit & integration tests..."
    cargo test --workspace --all-features
    if ($LASTEXITCODE -ne 0) { throw "cargo test failed" }

    Write-Host "==> Building release Windows C ABI DLL + import library..."
    cargo build --release -p hevc --features c-abi
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }

    Write-Host "==> Artifacts ready in target\release\ (hevc.dll, hevc.dll.lib, hevc.lib)"
    Write-Host "    C header: hevc\include\hevc.h"
}
finally {
    Pop-Location
}
