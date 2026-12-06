#!/bin/bash
#SBATCH --job-name=enxi-poi-table
#SBATCH --account=si670f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi/logs/02_build_poi_table_%j.out

mkdir -p /gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/cleaned-data
cd /gpfs/accounts/si670f26_class_root/si670f26_class/shared_data/group7/enxi
/home/enxi/mamba_envs/si670-dewey/bin/python 02_build_poi_table.py
