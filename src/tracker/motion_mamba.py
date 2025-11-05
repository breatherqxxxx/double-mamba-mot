import torch
import torch.nn as nn

# 我们优先尝试用真正的 Mamba SSM
try:
    from mamba_ssm import Mamba  # 你环境里已经能import成功
    USE_GRU_FALLBACK = False
except ImportError:
    # 如果 import 失败，就回退成 GRU
    Mamba = nn.GRU
    USE_GRU_FALLBACK = True
    print("=" * 80)
    print("Warning: mamba_ssm not available, falling back to GRU for motion model.")
    print("=" * 80)


class MambaMotionModel(nn.Module):
    """
    时序运动预测模型：
    输入: (B, T, 4)  → 最近T帧的 [cx, cy, w, h] (归一化到[0,1]，同train脚本)
    输出: (B, 4)     → 下一帧的 [cx, cy, w, h] (同归一化坐标系)

    这玩意儿就是用来替代/增强卡尔曼滤波的。
    """

    def __init__(self,
                 input_dim=4,
                 d_model=64,
                 d_state=16,
                 d_conv=4,
                 expand=2):
        super().__init__()

        # 把输入的4维 (cx,cy,w,h) 映射到更高维的时序隐状态空间
        self.input_proj = nn.Linear(input_dim, d_model)

        # 时序骨干：
        # 如果安装了 mamba-ssm，就用真正的 Mamba；
        # 否则用 GRU 模拟时序记忆，让代码也能跑通。
        if USE_GRU_FALLBACK:
            # GRU: (B,T,d_model) -> (B,T,d_model)
            self.seq_model = nn.GRU(
                input_size=d_model,
                hidden_size=d_model,
                batch_first=True,
            )
            self.is_gru = True
        else:
            # 真正的 Mamba 模型
            # Mamba 的 forward 通常是 (B,T,d_model) -> (B,T,d_model)
            self.seq_model = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            self.is_gru = False

        # 把最后一个时间步的隐藏状态映射回 bbox 参数 (cx,cy,w,h)
        self.output_proj = nn.Linear(d_model, input_dim)

    def forward(self, x_seq):
        """
        x_seq: torch.Tensor, shape (B, T, 4)
        return: torch.Tensor, shape (B, 4)
        """
        # 映射到 d_model 维
        x_proj = self.input_proj(x_seq)  # (B,T,d_model)

        # 时序处理
        if self.is_gru:
            # 对于GRU，返回 (output, h_n)
            seq_out, _ = self.seq_model(x_proj)  # seq_out: (B,T,d_model)
        else:
            # 对于Mamba，forward直接给 (B,T,d_model)
            seq_out = self.seq_model(x_proj)     # (B,T,d_model)

        # 我们只用最后一个时间步的隐藏状态
        last_step_feat = seq_out[:, -1, :]       # (B,d_model)

        # 回归下一帧的(cx,cy,w,h)
        pred = self.output_proj(last_step_feat)  # (B,4)
        return pred
