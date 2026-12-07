#!/bin/bash
#SBATCH --job-name=enxi-lr
#SBATCH --account=si670f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi/logs/07_lr_%j.out

cd /gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi
/home/enxi/mamba_envs/si670-dewey/bin/python 07_lr_rf.py lr
