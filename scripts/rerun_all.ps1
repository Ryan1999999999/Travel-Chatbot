# Re-train and re-evaluate every model on the audited labels (run from the project root, venv active):
#     .\scripts\rerun_all.ps1
# 1. archives the current reports in reports\before_audit\ (for the before / after table of the report)
# 2. reruns modules 1, 2, 3, the real-user learning curve, module 2 with real users, both LLM cascades (cached
#    answers: no new Groq call for sentences already judged), the final models and the Kaggle export
# Everything printed is also written to reports\rerun_log.txt. Takes about 20-30 min (CNN / BiLSTM seeds).
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"                                  # Arabic text through a pipe would crash Python on cp1252
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$archive = "reports\before_audit"
New-Item -ItemType Directory -Force $archive | Out-Null
foreach ($f in "category_summary.csv", "langid_baseline.txt", "langid_charcnn.txt", "travel_filter.txt",
               "real_user_curve.txt", "travel_filter_real.txt", "llm_category_cascade_v1.txt",
               "llm_travel_judge_v2.txt") {
    if (Test-Path "reports\$f") { Copy-Item "reports\$f" $archive -Force }
}
Get-ChildItem reports -Filter "category_*_*.txt" | Copy-Item -Destination $archive -Force
if (Test-Path reports\category_summary.csv) { Remove-Item reports\category_summary.csv }   # rebuilt below

$steps = @(
    "python scripts\langid_baseline.py",
    "python scripts\train_charcnn.py",
    "python scripts\train_category.py --model tfidf --mask none",
    "python scripts\train_category.py --model tfidf --mask entities",
    "python scripts\train_category.py --model cnn --mask none",
    "python scripts\train_category.py --model cnn --mask entities",
    "python scripts\train_category.py --model bilstm --mask none",
    "python scripts\train_category.py --model bilstm --mask entities",
    "python scripts\train_category.py --model minilm --mask none",
    "python scripts\train_category.py --model minilm --mask entities",
    "python scripts\train_category.py --model routed --mask entities",
    "python scripts\train_travel_filter.py",
    "python scripts\real_user_curve.py",
    "python scripts\travel_filter_real.py --save",
    "python scripts\llm_category_cascade.py --prompt v1",
    "python scripts\llm_travel_judge.py --prompt v2",
    "python scripts\train_final.py",
    "python scripts\export_for_kaggle.py",
    "python -m pytest tests -q"
)
$log = "reports\rerun_log.txt"
"rerun after label audit - $(Get-Date)" | Out-File $log -Encoding utf8
foreach ($s in $steps) {
    Write-Host "`n===== $s" -ForegroundColor Cyan
    "`n===== $s" | Out-File $log -Append -Encoding utf8
    cmd /c "$s 2>&1" | ForEach-Object { $_; $_ | Out-File $log -Append -Encoding utf8 }
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $s (see $log)" -ForegroundColor Red; exit 1 }
}
Write-Host "`nDone. Before: $archive\  After: reports\  Log: $log" -ForegroundColor Green
