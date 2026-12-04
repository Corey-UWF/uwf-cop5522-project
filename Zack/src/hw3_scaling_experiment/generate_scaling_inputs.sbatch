#!/bin/bash
#SBATCH --job-name=hw3-gen
#SBATCH --account=fsu125
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=hw3-gen-%j.out
#SBATCH --error=hw3-gen-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load cpu/0.17.3b
module load gcc/10.2.0/npcyll4
mkdir -p scaling-inputs
BUILD="$PWD/scaling-generator-${SLURM_JOB_ID}"
gcc -O3 -std=c11 -Wall -Wextra -pedantic generate_scaling_inputs.c -lm -o "$BUILD"
make_data() {
    local label=$1 n=$2 f=$3 h=$4 target="scaling-inputs/$1" tmp="scaling-inputs/.$1-${SLURM_JOB_ID}"
    if [[ -e "$target" ]]; then
        (cd "$target"; sha256sum -c inputs.sha256)
        grep -Fx "generator=v1 N=$n F=$f H=$h seed=20261130 exponent=0.8 average_degree=16" "$target/metadata.txt"
        echo "Using existing $target"
        return
    fi
    mkdir "$tmp"
    "$BUILD" "$n" "$f" "$h" "$tmp" 20261130 | tee "$tmp/metadata.txt"
    sha256sum generate_scaling_inputs.c > "$tmp/generator.sha256"
    (cd "$tmp"; sha256sum regular-A.csr clustered-strong-A.csr X.dense W.dense metadata.txt generator.sha256 > inputs.sha256)
    mv -T "$tmp" "$target"
}
for label in ${SCALING_GENERATE:-medium intermediate large wide}; do
    case "$label" in
        medium) make_data medium 100000 128 64;;
        intermediate) make_data intermediate 200000 128 64;;
        large) make_data large 400000 128 64;;
        wide) make_data wide 100000 512 256;;
        *) echo "Unknown dataset $label" >&2; exit 1;;
    esac
done
