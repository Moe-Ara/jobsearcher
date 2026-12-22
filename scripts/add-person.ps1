# Give another person their own JobSearcher on this computer: own profile, CV, jobs, mailbox and password,
# on its own port (8001, 8002, ...). Shares the app image and the local AI models (Ollama) with yours.
#
#   scripts\add-person.ps1 Anna          create Anna's copy (or update and restart it after you rebuilt the app)
#   docker compose -p jobsearcher-anna --env-file people\anna\compose.env down    stop it
#   delete the folder people\anna afterwards (and: docker volume rm jobsearcher-anna_appdb) to remove everything
param([Parameter(Mandatory = $true)][string]$Name)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$slug = ($Name.ToLower() -replace "[^a-z0-9]+", "-").Trim("-")
if (-not $slug) { throw "Use letters or digits in the name" }
$home_ = "people/$slug"
$composeEnv = "$home_/compose.env"

if (-not (Test-Path $composeEnv)) {
    $used = @(8000) + @(Get-ChildItem people -Filter compose.env -Recurse -ErrorAction SilentlyContinue |
        ForEach-Object { (Select-String -Path $_.FullName -Pattern "^APP_PORT=(\d+)").Matches.Groups[1].Value } | ForEach-Object { [int]$_ })
    $port = ($used | Measure-Object -Maximum).Maximum + 1
    New-Item -ItemType Directory -Force "$home_/data", "$home_/config" | Out-Null
    $bind = "127.0.0.1"; $local = @()
    if (Test-Path .env) {
        $mine = Get-Content .env
        $b = $mine | Where-Object { $_ -match "^BIND_ADDRESS=" } | Select-Object -First 1
        if ($b) { $bind = $b.Split("=", 2)[1] }
        # only the local-model settings are shared — never your keys, mailbox or password
        $local = $mine | Where-Object { $_ -match "^LOCAL_" -and $_ -notmatch "^LOCAL_LLM_BASE_URL=" }
    }
    $local += "LOCAL_LLM_BASE_URL=http://host.docker.internal:11435"
    [IO.File]::WriteAllLines("$PWD/$home_/.env", [string[]]$local)
    [IO.File]::WriteAllLines("$PWD/$composeEnv", [string[]]@(
        "CONTAINER_NAME=jobsearcher-$slug", "APP_PORT=$port", "JS_HOME=./$home_", "JS_INSTANCE=$slug",
        "BIND_ADDRESS=$bind", "PEOPLE_MOUNT=./$home_/data/.no-people", "LOCAL_LLM_ENABLED=true", "LOCAL_LLM_BASE_URL=http://host.docker.internal:11435"))
}
$port = (Select-String -Path $composeEnv -Pattern "^APP_PORT=(\d+)").Matches.Groups[1].Value

docker compose -p "jobsearcher-$slug" --env-file $composeEnv up -d --no-deps app
if ($LASTEXITCODE -ne 0) { throw "docker compose failed" }

$ip = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.PrefixOrigin -in "Dhcp", "Manual" -and $_.IPAddress -notmatch "^(127|169\.254|172\.)" } | Select-Object -First 1).IPAddress
Write-Host ""
Write-Host "$Name's JobSearcher: http://localhost:$port"
if ($ip) { Write-Host "From a phone or another computer on this Wi-Fi: http://${ip}:$port" }
Write-Host "Opening it the first time starts the setup assistant (name, CV, what they look for, password)."
