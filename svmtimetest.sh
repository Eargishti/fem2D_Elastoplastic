#!/usr/bin/env bash

for i in "hi" "hello" "how are you"; do
    echo "$i"
done

average_samples=4

for i in "none" "FINE_GRAIN_SYSTEM_ATOMICS" "FINE_GRAIN_BUFFER_ATOMICS" "FINE_GRAIN_SYSTEM" "FINE_GRAIN_BUFFER" "COARSE_GRAIN_BUFFER"; do
    total_t=0

    for ((j = 1; j <= average_samples; j++)); do
        elapsed_time=$(RUSTICL_ENABLE=radeonsi ./verification2Dquad \
            --solver=custom \
            --nel=1960 \
            --TractioinOverYieldStress=1.2 \
            --LoadIncrements=50 \
            --maxNewtonIter=55 \
            --maxPCGIter=15000 \
            --checkEvery=32 \
            --min_work_group_size=256 \
            --svmType="$i" | awk '/Elapsed time:/ {print $3}')

        if [[ -z "$elapsed_time" ]]; then
            echo "Warning: No elapsed time captured for $i (sample $j)" >&2
            continue
        fi

        total_t=$(awk -v sum="$total_t" -v val="$elapsed_time" 'BEGIN { print sum + val }')
    done

    avg_t=$(awk -v sum="$total_t" -v count="$average_samples" 'BEGIN { printf "%.4f", sum / count }')
    echo "$i - Average Elapsed time: $avg_t"
done
