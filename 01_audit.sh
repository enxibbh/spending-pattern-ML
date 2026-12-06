#!/bin/bash
#SBATCH --job-name=enxi-audit
#SBATCH --account=si670f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi/audit/audit_%j.out

cd /gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi
/home/enxi/mamba_envs/si670-dewey/bin/python 01_audit.py
