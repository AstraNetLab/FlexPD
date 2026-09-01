"""PSO 模仿学习调度器配置。"""
from typing import List, Optional


class PSOImitationConfig:
    def __init__(self):
        # ---------- 模型 ----------
        self.model_path: str = "test/models/offline_pso_model.pth"
        self.hidden_dims: List[int] = [128, 256, 128]
        self.plot_dir: Optional[str] = None

        # ---------- 输入特征维度 ----------
        self.p_feat_dim: int = 3
        self.d_feat_dim: int = 3
        self.net_feat_dim: int = 2
        self.req_feat_dim: int = 1

        # ---------- 推理模式 ----------
        self.train_mode: bool = False  # 只推理，不训练

    _VALID_FIELDS = {
        'model_path', 'hidden_dims', 'plot_dir',
        'p_feat_dim', 'd_feat_dim', 'net_feat_dim', 'req_feat_dim',
        'train_mode',
    }

    @classmethod
    def from_dict(cls, d) -> "PSOImitationConfig":
        c = cls()
        if d is None:
            return c
        if hasattr(d, '_data'):
            d = d._data
        if not isinstance(d, dict):
            return c
        for k, v in d.items():
            if k in cls._VALID_FIELDS and v is not None:
                setattr(c, k, v)
        return c