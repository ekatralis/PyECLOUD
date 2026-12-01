#!/usr/bin/env bash
set -u

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

failed_tests="failed_tests.txt"
: > "$failed_tests"
rm -rf outputs
rm -f output_*.png

if ! mpiexec -n 4 python simulation_check.py; then
    printf '%s\n' "mpiexec -n 4 python simulation_check.py failed" >> "$failed_tests"
fi

# One figure per MPI rank
mkdir -p outputs
for rank in 00 01 02 03; do
    if [ -f "output_$rank.png" ]; then
        if ! mv "output_$rank.png" outputs/; then
            printf '%s\n' "Could not move output_$rank.png into outputs/" >> "$failed_tests"
        fi
    else
        printf '%s\n' "simulation_check.py did not create output_$rank.png" >> "$failed_tests"
    fi
done

if [ -s "$failed_tests" ]; then
    echo "Parallel buildup test failed; see $failed_tests"
    exit 1
fi

echo "Parallel buildup test completed successfully."
