#!/bin/sh
set -eu
bin="${1:-build}/comfort_plate"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
"$bin" solve fixtures/demo.plate "$scratch/result.plate-result" > "$scratch/solve.txt"
cat "$scratch/solve.txt"
"$bin" verify "$scratch/result.plate-result"
"$bin" study fixtures/demo.plate 8 16 32
sed 's/grid 32 32/grid 64 64/' fixtures/demo.plate > "$scratch/fine.plate"
"$bin" solve "$scratch/fine.plate" > "$scratch/fine.txt"
cat "$scratch/fine.txt"
awk -F= '/^peak_rss_kib=/{if ($2 > 65536 || $2 <= 0) exit 1; seen=1} END {if (!seen) exit 1}' "$scratch/fine.txt"
echo 'normal_memory_pass=yes limit_kib=65536'
"${2:-build-asan}/comfort_plate" solve fixtures/demo.plate > "$scratch/asan.txt"
grep '^max_error=.*passed=yes' "$scratch/asan.txt"
echo 'asan_boundary_case_pass=yes'
# 双材料分区工况：双侧温度误差、界面通量误差与逐级细化，64x64、20ms。
"$bin" solve fixtures/bimaterial.plate > "$scratch/bimaterial.txt"
cat "$scratch/bimaterial.txt"
grep '^max_error=.*passed=yes' "$scratch/bimaterial.txt"
"$bin" study fixtures/bimaterial.plate 16 32 64 > "$scratch/bimaterial_study.txt"
cat "$scratch/bimaterial_study.txt"
grep '^convergence_pass=yes accuracy_pass=yes' "$scratch/bimaterial_study.txt"
awk -F= '/^peak_rss_kib=/{if ($2 > 65536 || $2 <= 0) exit 1; seen=1} END {if (!seen) exit 1}' "$scratch/bimaterial.txt"
echo 'partition_memory_pass=yes limit_kib=65536'
# ASan 下核验界面与角点组合边界。
"${2:-build-asan}/comfort_plate" solve fixtures/bimaterial.plate > "$scratch/bimaterial_asan.txt"
grep '^max_error=.*passed=yes' "$scratch/bimaterial_asan.txt"
"${2:-build-asan}/comfort_plate" study fixtures/bimaterial.plate 16 32 64 > "$scratch/bimaterial_study_asan.txt"
grep '^convergence_pass=yes accuracy_pass=yes' "$scratch/bimaterial_study_asan.txt"
echo 'asan_partition_boundary_case_pass=yes'
