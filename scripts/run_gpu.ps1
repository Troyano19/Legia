# Cada modelo se carga UNA vez y se ejecutan con el todas las configuraciones de RAG pedidas.
# Carril GPU (Windows + Docker Desktop): para cada modelo llamacpp arranca llama-server (Vulkan, en Windows),
# espera a que este listo, ejecuta el banco en Docker contra ese servidor y lo detiene.
#
# Uso (PowerShell, desde la carpeta del proyecto):
#   .\scripts\run_gpu.ps1 -Phase evaluation
#   .\scripts\run_gpu.ps1 -Phase evaluation -Arms none,ambas     # por defecto -Arms all (sin RAG + todos los brazos)
#   .\scripts\run_gpu.ps1 -Phase latency
#   .\scripts\run_gpu.ps1 -Phase evaluation -Models gemma-3-1b,qwen3-1.7b -Runs 1
# Requisitos: llama-server.exe (build Vulkan de llama.cpp) en -LlamaServer o en el PATH; GGUF ya generados (prepare-gguf).
param(
  [Parameter(Mandatory=$true)][ValidateSet("validation","screening","evaluation","latency")][string]$Phase,
  [string[]]$Models = @("lfm2-350m","gemma-3-1b","llama-3.2-1b","qwen3-1.7b"),
  [string[]]$Arms = @("all"),
  [int]$Runs = 0,
  [int]$Limit = 0,
  [int]$Port = 8080,
  [int]$Threads = 0,
  [string]$LlamaServer = "llama-server.exe"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force -Path results\logs | Out-Null

foreach ($m in $Models) {
  Write-Host "=== $m ===" -ForegroundColor Cyan
  # argumentos del servidor (la ruta del GGUF es relativa a esta carpeta; se ejecuta con ella como directorio de trabajo)
  $sc = @("compose","run","--rm","-T","bench","serve-cmd","--model",$m,"--port","$Port")
  if ($Threads -gt 0) { $sc += @("--threads","$Threads") }
  $line = & docker @sc
  if ($LASTEXITCODE -ne 0) { throw "serve-cmd fallo para $m" }
  $line = ($line | Select-Object -Last 1).Trim()
  $log = "results\logs\llama-server-$m.log"
  $proc = Start-Process -FilePath $LlamaServer -ArgumentList $line -PassThru -NoNewWindow -WorkingDirectory (Get-Location).Path `
            -RedirectStandardOutput $log -RedirectStandardError "$log.err"
  try {
    $ok = $false
    for ($i = 0; $i -lt 180; $i++) {                       # hasta 6 min cargando el modelo
      Start-Sleep -Seconds 2
      if ($proc.HasExited) { throw "llama-server termino (ver $log.err)" }
      try { if ((Invoke-WebRequest -UseBasicParsing "http://localhost:$Port/health").StatusCode -eq 200) { $ok = $true; break } } catch {}
    }
    if (-not $ok) { throw "llama-server no respondio a tiempo (ver $log.err)" }
    $args = @("compose","run","--rm","-T","-e","LLAMA_SERVER_URL=http://host.docker.internal:$Port","bench","run","--phase",$Phase,"--models",$m)
    $args += @("--arms") + $Arms
    if ($Runs -gt 0)  { $args += @("--runs","$Runs") }
    if ($Limit -gt 0) { $args += @("--limit","$Limit") }
    & docker @args
  } finally {
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    Start-Sleep -Seconds 3                                  # libera la VRAM antes del siguiente modelo
  }
}
Write-Host "Carril GPU terminado." -ForegroundColor Green
