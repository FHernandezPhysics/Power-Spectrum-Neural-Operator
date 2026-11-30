#!/usr/bin/bash
#SBATCH -p medium-96core
#SBATCH -o %u-%x-%A.txt
micromamba activate cosmo
python3 fno_train.py
exit
