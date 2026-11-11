#!/bin/bash
# sh scripts/ood/amhmc/test/cifar100_test_amhmc.sh

export CUDA_VISIBLE_DEVICES=0

python scripts/eval_ood.py \
   --id-data cifar100 \
   --root ./results/cifar100_amhmc_net_amhmc_e20_lr0.01_default \
   --postprocessor amhmc \
   --save-score --save-csv

