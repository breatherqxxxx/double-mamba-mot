import numpy as np


class KalmanFilter:
    """
    一个用于目标追踪的简单卡尔曼滤波器实现。
    状态空间模型:
        x_k = F * x_{k-1} + w_{k-1}  (过程模型)
        z_k = H * x_k + v_k         (测量模型)
    其中:
        x: 状态向量 [cx, cy, a, h, v_cx, v_cy, v_a, v_h]
        z: 测量向量 [cx, cy, a, h]
        F: 状态转移矩阵
        H: 测量矩阵
        w: 过程噪声
        v: 测量噪声
    """

    def __init__(self):
        self.dt = 1.0  # 时间步长

        # 状态向量维度
        self.dim_x = 8
        # 测量向量维度
        self.dim_z = 4

        # 状态向量 x: [cx, cy, a, h, v_cx, v_cy, v_a, v_h]
        self.x = np.zeros((self.dim_x, 1))
        # 状态协方差矩阵 P
        self.P = np.eye(self.dim_x)

        # 状态转移矩阵 F (恒速模型)
        self.F = np.eye(self.dim_x)
        for i in range(4):
            self.F[i, i + 4] = self.dt

        # 测量矩阵 H
        self.H = np.eye(self.dim_z, self.dim_x)

        # 过程噪声协方差矩阵 Q
        # 过程噪声代表了模型预测的不确定性
        q_pos_std = 0.05  # 位置的过程噪声标准差
        q_vel_std = 0.00625  # 速度的过程噪声标准差
        q_diag = np.array([q_pos_std ** 2] * 4 + [q_vel_std ** 2] * 4)
        self.Q = np.diag(q_diag)

        # 测量噪声协方差矩阵 R
        # 测量噪声代表了检测器（测量）的不确定性
        r_std = 0.1  # 测量的标准差
        self.R = np.diag([r_std ** 2] * 4)

    def initiate(self, measurement: np.ndarray):
        """
        使用第一次的测量值初始化状态向量。

        参数:
            measurement (np.ndarray): 测量向量 [cx, cy, a, h]。
        """
        self.x[:4] = measurement.reshape(4, 1)
        # 初始协方差可以设置得大一些，表示初始状态不确定性高
        self.P = np.diag([0.1 ** 2] * 4 + [0.01 ** 2] * 4)

    def predict(self):
        """
        执行卡尔曼滤波器的预测步骤。
        """
        # 预测状态: x_k|k-1 = F * x_k-1|k-1
        self.x = self.F @ self.x
        # 预测协方差: P_k|k-1 = F * P_k-1|k-1 * F^T + Q
        self.P = (self.F @ self.P @ self.F.T) + self.Q

    def update(self, measurement: np.ndarray):
        """
        执行卡尔曼滤波器的更新（修正）步骤。

        参数:
            measurement (np.ndarray): 当前帧的测量向量 [cx, cy, a, h]。
        """
        z = measurement.reshape(4, 1)

        # 计算卡尔曼增益 K
        # S = H * P_k|k-1 * H^T + R
        S = self.H @ self.P @ self.H.T + self.R
        # K = P_k|k-1 * H^T * S^{-1}
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # 更新状态: x_k|k = x_k|k-1 + K * (z_k - H * x_k|k-1)
        y = z - self.H @ self.x  # 测量残差 (innovation)
        self.x = self.x + K @ y

        # 更新协方差: P_k|k = (I - K * H) * P_k|k-1
        I = np.eye(self.dim_x)
        self.P = (I - K @ self.H) @ self.P

    @property
    def state(self) -> np.ndarray:
        return self.x.flatten()