#!/bin/bash
#SBATCH --job-name=run_vista
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:v100:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --output=/projects/_hdd/ziyan01/sg3d/logs/%j.log
#SBATCH --error=/projects/_hdd/ziyan01/sg3d/logs/%j.err

source ~/.bashrc
module load CUDA/11.7.0
module load GCC/11.4.0

# 2. 激活环境
source activate sg3d

# 1. 在你的项目目录下创建一个稳定的临时文件夹
mkdir -p /projects/ziyan01/tmp

# 2. 设置环境变量，让所有临时文件都写到这里
export TMPDIR=/projects/ziyan01/tmp
export WANDB_DIR=/projects/ziyan01/tmp
export WANDB_CACHE_DIR=/projects/ziyan01/tmp/.cache

# 3. 增加 wandb 启动的容错上限（秒）
export WANDB_SERVICE_WAIT=300

export OMP_NUM_THREADS=16
# 3. 设置路径并运行
cd /projects/_hdd/ziyan01/sg3d

python3 run.py --config-path configs/vista --config-name sequential-sceneverse.yaml