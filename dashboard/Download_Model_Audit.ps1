$ErrorActionPreference = 'Stop'
$repo = 'able-t22/multizone-cooling-ml'
$workflow = 'model-generalization-audit.yml'
$branch = 'research/model-generalization-evaluation'

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI is required. Install it from https://cli.github.com/ and run 'gh auth login'."
}
gh auth status | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "GitHub CLI is not authenticated. Run 'gh auth login' and retry."
}

Write-Host "Finding the latest successful five-seed model generalization audit..." -ForegroundColor Cyan
$runs = gh api "repos/$repo/actions/workflows/$workflow/runs?branch=$branch&per_page=30" | ConvertFrom-Json
$run = $runs.workflow_runs |
    Where-Object { $_.status -eq 'completed' -and $_.conclusion -eq 'success' } |
    Sort-Object created_at -Descending |
    Select-Object -First 1
if (-not $run) {
    throw "No successful model generalization audit found on $branch."
}

$artifacts = gh api "repos/$repo/actions/runs/$($run.id)/artifacts?per_page=100" | ConvertFrom-Json
$artifact = $artifacts.artifacts |
    Where-Object { $_.name -eq 'model-generalization-audit' -and -not $_.expired } |
    Select-Object -First 1
if (-not $artifact) {
    throw "The model generalization audit artifact is missing or expired."
}

New-Item -ItemType Directory -Force -Path 'dashboard_data/model_audit' | Out-Null
Write-Host "Downloading audit model from run $($run.id)..." -ForegroundColor Cyan
gh run download $run.id --repo $repo --name $artifact.name --dir 'dashboard_data/model_audit'
if ($LASTEXITCODE -ne 0) {
    throw "Model audit artifact download failed."
}
if (-not (Test-Path 'dashboard_data/model_audit/thermal_filtered_best.joblib')) {
    throw "The audit artifact did not contain thermal_filtered_best.joblib."
}
if (-not (Test-Path 'dashboard_data/model_audit/model_generalization_metrics.json')) {
    throw "The audit artifact did not contain model_generalization_metrics.json."
}
Write-Host "Filtered best model and generalization report are ready." -ForegroundColor Green
