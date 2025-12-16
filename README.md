# HomographyNet - 端到端单应性估计网络

端到端的深度学习单应性估计网络，基于 XFeat 特征提取器，支持直接回归单应性矩阵。

## 文档


## 快速开始

### 基础训练（使用改进的loss）
python train.py --data_dir /path/to/images \
    --epochs 100 \
    --batch_size 32 \
    --corner_weight 1.0 \
    --flow_weight 0.5 \
    --param_weight 0.1 \
    --use_robust_corner \
    --homography_type 4point

# 带课程学习的训练
python train.py --data_dir /path/to/images \
    --epochs 100 \
    --use_curriculum \
    --difficulty 0.4

# 带XFeat监督的训练（更高精度但较慢）
python train.py --data_dir /path/to/images \
    --xfeat_weight 0.3 \
    --xfeat_prob 0.1 \
    --xfeat_weights_path /home/wy/model_pipeline/match/weights/xfeat.pt