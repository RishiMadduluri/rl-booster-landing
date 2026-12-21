#!/bin/bash
# Chain the curriculum with Slurm dependencies: each stage warm-starts from the previous one.
# usage: bash hpc3/curriculum.sh residual     (or flat)
MODE=${1:-residual}; prev=""; dep=""
for TASK in drop terminal landing_burn landing_burn_dr catch; do
  INIT=${prev:+runs/${prev}_${MODE}_s0/last.pt}
  jid=$(sbatch --parsable ${dep:+--dependency=afterok:$dep} --export=ALL,TASK=$TASK,MODE=$MODE,STEPS=1e8,INIT=$INIT hpc3/train.slurm)
  echo "$TASK -> job $jid"; dep=$jid; prev=$TASK
done
