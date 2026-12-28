param(
    [string]$RepoName = "water-mark-remove-",
    [switch]$Private
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Locate gh.exe even if PATH hasn't refreshed after winget install
$ghCmd = Get-Command gh -ErrorAction SilentlyContinue
if ($ghCmd) {
    $gh = $ghCmd.Source
} elseif (Test-Path "C:\Program Files\GitHub CLI\gh.exe") {
    $gh = "C:\Program Files\GitHub CLI\gh.exe"
} else {
    Write-Host "[ERROR] GitHub CLI (gh) not found. Install with: winget install --id GitHub.cli" -ForegroundColor Red
    exit 1
}

Write-Host "=== Watermark Remover Studio -> GitHub Auto-Uploader ===" -ForegroundColor Cyan

# 1. Authenticate if needed
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $gh auth status 2>&1 | Out-Null
$authExit = $LASTEXITCODE
$ErrorActionPreference = $prevEAP
if ($authExit -ne 0) {
    Write-Host "`n[1/4] GitHub login required. Opening browser sign-in..." -ForegroundColor Yellow
    & $gh auth login --web --hostname github.com --git-protocol https
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] GitHub login failed or was cancelled." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "`n[1/4] Already signed in to GitHub." -ForegroundColor Green
}

# Configure git credential helper for gh
& $gh auth setup-git | Out-Null

# 2. Configure git user.name / user.email automatically from GitHub profile if unset
$gitName = git config user.name
$gitEmail = git config user.email
if (-not $gitName -or -not $gitEmail) {
    Write-Host "[2/4] Setting Git identity from your GitHub account..." -ForegroundColor Yellow
    $userJson = & $gh api user | ConvertFrom-Json
    if (-not $gitName) {
        $resolvedName = if ($userJson.name) { $userJson.name } else { $userJson.login }
        git config user.name $resolvedName
    }
    if (-not $gitEmail) {
        $resolvedEmail = if ($userJson.email) { $userJson.email } else { "$($userJson.id)+$($userJson.login)@users.noreply.github.com" }
        git config user.email $resolvedEmail
    }
}
Write-Host "  Git author: $(git config user.name) <$(git config user.email)>" -ForegroundColor DarkGray

# 3. Stage & commit
Write-Host "[3/4] Committing repository files..." -ForegroundColor Yellow
git add .
$pending = git status --porcelain
if ($pending) {
    git commit -m "Update: Watermark Remover Studio" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] git commit failed." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "  Nothing new to commit." -ForegroundColor DarkGray
}

# Ensure branch is named main
git branch -M main

# 4. Create GitHub repo (if no origin remote) and push
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$origin = (git remote get-url origin 2>$null)
$originExit = $LASTEXITCODE
$ErrorActionPreference = $prevEAP
if ($originExit -ne 0 -or -not $origin) {
    $visibility = if ($Private) { "--private" } else { "--public" }
    Write-Host "[4/4] Creating GitHub repo '$RepoName' ($visibility) and pushing..." -ForegroundColor Yellow
    & $gh repo create $RepoName $visibility --source=. --remote=origin --push
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Failed to create/push repository. If '$RepoName' already exists, run with -RepoName <new-name>." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "[4/4] Pushing changes to $origin ..." -ForegroundColor Yellow
    git push -u origin main
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] git push failed." -ForegroundColor Red
        exit 1
    }
}

$repoUrl = (& $gh repo view --json url -q .url).Trim()
Write-Host "`nDONE! Your repository is live on GitHub:" -ForegroundColor Green
Write-Host "  Repo    : $repoUrl" -ForegroundColor White
Write-Host "  Actions : $repoUrl/actions" -ForegroundColor White
