# ============================================================
# run_all.ps1 — Complete overnight experiment sweep
# Run: powershell -ExecutionPolicy Bypass -File run_all.ps1
# ============================================================

# Disable laptop sleep
powercfg /change standby-timeout-ac 0

$device = "cuda"
$log = "logs"
New-Item -ItemType Directory -Force -Path $log | Out-Null
New-Item -ItemType Directory -Force -Path "results" | Out-Null

Write-Host "=== PHASE 1: Lorenz wd=1e-1, seeds 1-4 (the main result) ==="
foreach ($seed in 1,2,3,4) {
    Write-Host "--- Lorenz wd=1e-1 seed=$seed ---"
    python scripts/train_and_monitor.py `
        --system lorenz --wd 1e-1 --seed $seed `
        --device $device --n_steps 50000 --log_every 2000 `
        2>&1 | Tee-Object "logs/lorenz_wd0.1_seed${seed}.log"

    python scripts/extract_checkpoints.py `
        --system lorenz --wd 1e-1 --seed $seed `
        2>&1 | Tee-Object "logs/lorenz_wd0.1_seed${seed}_extract.log"

    python scripts/control_finite_diff.py `
        --system lorenz --wd 1e-1 --seed $seed `
        2>&1 | Tee-Object "logs/lorenz_wd0.1_seed${seed}_fd.log"
}

Write-Host "=== PHASE 2: Duffing wd=1e-1, seeds 0-2 ==="
foreach ($seed in 0,1,2) {
    Write-Host "--- Duffing wd=1e-1 seed=$seed ---"
    python scripts/train_and_monitor.py `
        --system duffing --wd 1e-1 --seed $seed `
        --device $device --n_steps 50000 --log_every 2000 `
        2>&1 | Tee-Object "logs/duffing_wd0.1_seed${seed}.log"

    python scripts/extract_checkpoints.py `
        --system duffing --wd 1e-1 --seed $seed `
        2>&1 | Tee-Object "logs/duffing_wd0.1_seed${seed}_extract.log"

    python scripts/control_finite_diff.py `
        --system duffing --wd 1e-1 --seed $seed `
        2>&1 | Tee-Object "logs/duffing_wd0.1_seed${seed}_fd.log"
}

Write-Host "=== PHASE 3: Lorenz other WDs, seed 0 (already trained, just FD control) ==="
foreach ($wd in "1e-4","1e-3","1e-2") {
    python scripts/control_finite_diff.py `
        --system lorenz --wd $wd --seed 0
}

Write-Host "=== ALL DONE ==="
# Re-enable sleep
powercfg /change standby-timeout-ac 30
