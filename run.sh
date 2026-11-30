#!/usr/bin/bash
#SBATCH -p medium-96core
#SBATCH -o %u-%x-%A.txt
#micromamba activate cosmo

python3 fno_train.py
echo -e "Subject: FNO Training\n\n Base test complete." | msmtp fernando.hernandez.1@stonybrook.edu

python3 norm_test/nt_train.py
echo -e "Subject: FNO Training\n\n Norm test complete." | msmtp fernando.hernandez.1@stonybrook.edu
exit
