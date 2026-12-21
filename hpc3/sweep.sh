#!/bin/bash
# Submit the main GPU training sweep on HPC3. Run from the repo root on a LOGIN node; all compute runs in Slurm jobs.
#   bash hpc3/sweep.sh            # residual PPO on the hard stages + a flat-PPO curriculum, 3 seeds each
# Override: STEPS=2e8 SEEDS="0 1 2 3" PART=free-gpu bash hpc3/sweep.sh
set -e
STEPS=${STEPS:-1e8}; SEEDS=${SEEDS:-"0 1 2"}; PART=${PART:-free-gpu}
mkdir -p /pub/$USER/logs runs results
submit() {  # task mode seed init dependency
  sbatch --parsable -p "$PART" ${5:+--dependency=afterok:$5} --array="$3" \
    --export=ALL,TASK=$1,MODE=$2,STEPS=$STEPS,INIT=$4 hpc3/train.slurm
}
for s in $SEEDS; do
  # residual PPO on top of the cascade: the stages where the classical stack struggles
  for t in landing_burn landing_burn_dr catch; do echo "residual $t seed $s -> $(submit $t residual $s '')"; done
  # flat PPO from scratch with a curriculum: drop -> terminal -> landing_burn -> catch, each warm-started
  j1=$(submit drop flat $s ''); j2=$(submit terminal flat $s runs/drop_flat_s$s/last.pt $j1)
  j3=$(submit landing_burn flat $s runs/terminal_flat_s$s/last.pt $j2); j4=$(submit catch flat $s runs/terminal_flat_s$s/last.pt $j2)
  echo "flat curriculum seed $s -> $j1 $j2 $j3 $j4"
done
squeue -u $USER
