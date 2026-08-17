foreach ($seed in 0,1,2,3,4) {
    foreach ($wd in "1e-4","1e-3","1e-2","1e-1") {
        Write-Host "=== Lorenz wd=$wd seed=$seed ==="
        python scripts/extract_checkpoints.py --system lorenz --wd $wd --seed $seed
        python scripts/control_finite_diff.py --system lorenz --wd $wd --seed $seed
    }
}
