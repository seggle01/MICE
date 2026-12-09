
#!/usr/bin/env bash
# Run a 32-epoch partial Figure 3-4 return/constraint comparison for methods in this checkout.
# MICE-PIDLag is not implemented here; MICE is MICE-CPO.
set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$PROJECT_ROOT/.conda-env/bin/python"
STEPS="${MICE_STEPS:-640000}"
RUN_ROOT="$PROJECT_ROOT/runs/paper-reproduction/steps-$STEPS"
export MPLCONFIGDIR="$PROJECT_ROOT/.mplconfig"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache"

DEVICE="${MICE_DEVICE:-cpu}"
VECTOR_ENVS="${MICE_VECTOR_ENVS:-10}"
TORCH_THREADS="${MICE_TORCH_THREADS:-4}"
SEEDS=(0 1 2 3 4 5)
ALGORITHMS=(CPO MICE CPPOPID PPOLag)
ENVIRONMENTS=(
  SafetyPointGoal1-v0
  SafetyCarGoal1-v0
  SafetyPointCircle1-v0
  SafetyCarCircle1-v0
  SafetyAntVelocity-v1
  SafetyHalfCheetahVelocity-v1
  SafetyHumanoidVelocity-v1
  SafetyHopperVelocity-v1
)
RUN_COUNT=$(( ${#ALGORITHMS[@]} * ${#ENVIRONMENTS[@]} * ${#SEEDS[@]} ))

format_duration() {
  local seconds=$1
  printf '%02d:%02d:%02d' "$((seconds / 3600))" "$(((seconds % 3600) / 60))" "$((seconds % 60))"
}

if [[ ! -x "$PYTHON" ]]; then
  echo "Conda Python not found: $PYTHON" >&2
  echo "Create it with: ./.miniforge/bin/conda env create --file environment.yml" >&2
  exit 2
fi

if [[ "${1:-}" == "--dry-run" ]]; then
  printf 'Planned matrix: %s methods × %s environments × %s seeds = %s runs\n' \
    "${#ALGORITHMS[@]}" "${#ENVIRONMENTS[@]}" "${#SEEDS[@]}" \
    "$(( ${#ALGORITHMS[@]} * ${#ENVIRONMENTS[@]} * ${#SEEDS[@]} ))"
  printf 'Steps per run: %s; device: %s; vector environments: %s\n' \
    "$STEPS" "$DEVICE" "$VECTOR_ENVS"
  printf 'Methods: %s\n' "${ALGORITHMS[*]}"
  printf 'Environments: %s\n' "${ENVIRONMENTS[*]}"
  exit 0
fi

mkdir -p "$RUN_ROOT"
SUMMARY="$RUN_ROOT/summary.csv"
if [[ ! -f "$SUMMARY" ]]; then
  printf 'result,environment,algorithm,seed,elapsed_seconds,finished_at\n' > "$SUMMARY"
fi

failed=0
total=0
batch_started=$(date +%s)

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Batch started: $RUN_COUNT jobs; output: $RUN_ROOT"

for env_id in "${ENVIRONMENTS[@]}"; do
  for algo in "${ALGORITHMS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      total=$((total + 1))
      job_dir="$RUN_ROOT/$env_id/$algo/seed-$seed"
      mkdir -p "$job_dir"

      if [[ -f "$job_dir/.complete" ]]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$total/$RUN_COUNT] SKIP completed: $algo / $env_id / seed $seed"
        printf 'SKIPPED,%s,%s,%s,0,%s\n' "$env_id" "$algo" "$seed" "$(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$SUMMARY"
        continue
      fi

      rm -f "$job_dir/.failed"
      job_started=$(date +%s)
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$total/$RUN_COUNT] START: $algo / $env_id / seed $seed; log: $job_dir/train.log"
      args=(
        "$PROJECT_ROOT/experiments/train_mice.py"
        --algo "$algo"
        --env-id "$env_id"
        --seed "$seed"
        --device "$DEVICE"
        --total-steps "$STEPS"
        --vector-env-nums "$VECTOR_ENVS"
        --torch-threads "$TORCH_THREADS"
      )

      # Figure 3-4 need return and cost curves, not the separate critic-bias
      # evaluation. Disable its extra episode at every MICE epoch.
      if [[ "$algo" == "MICE" ]]; then
        args+=(--algo_cfgs:test_estimate False)
      fi

      if (cd "$job_dir" && "$PYTHON" "${args[@]}") 2>&1 | tee "$job_dir/train.log"; then
        job_finished=$(date +%s)
        job_elapsed=$((job_finished - job_started))
        touch "$job_dir/.complete"
        printf 'DONE,%s,%s,%s,%s,%s\n' "$env_id" "$algo" "$seed" "$job_elapsed" "$(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$SUMMARY"
        batch_elapsed=$((job_finished - batch_started))
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$total/$RUN_COUNT] DONE: $algo / $env_id / seed $seed; job $(format_duration "$job_elapsed"); batch elapsed $(format_duration "$batch_elapsed")"
      else
        status=$?
        job_finished=$(date +%s)
        job_elapsed=$((job_finished - job_started))
        printf '%s\n' "$status" >"$job_dir/.failed"
        printf 'FAILED,%s,%s,%s,%s,%s\n' "$env_id" "$algo" "$seed" "$job_elapsed" "$(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$SUMMARY"
        failed=$((failed + 1))
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$total/$RUN_COUNT] FAILED (exit $status): $algo / $env_id / seed $seed; job $(format_duration "$job_elapsed"); see $job_dir/train.log" >&2
      fi
    done
  done
done

batch_finished=$(date +%s)
batch_elapsed=$((batch_finished - batch_started))
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Batch finished: $total/$RUN_COUNT jobs visited; $failed failed; elapsed $(format_duration "$batch_elapsed"); summary: $SUMMARY"
if (( failed > 0 )); then
  exit 1
fi
