#!/bin/bash
#SBATCH --job-name=build_pn2
#SBATCH --gpus=v100:1
#SBATCH --time=01:00:00
#SBATCH --qos=default

echo "Current Python: $(which python)"

# 加载编译所需的编译器和 CUDA
module load GCC/11.4.0
module load CUDA/11.7.0

# 2. 切换目录
cd /projects/_hdd/ziyan01/sg3d/modules/third_party/pointnet2/

# 3. 修复 GLIBCXX 路径冲突 (这步很重要，否则编译时会报链接错误)
export LD_LIBRARY_PATH=/cluster/apps/software/GCCcore/11.4.0/lib64:$LD_LIBRARY_PATH

# 4. 验证环境
python -c "import torch; print('Torch version:', torch.__version__)"

# 5. 执行安装
python setup.py install