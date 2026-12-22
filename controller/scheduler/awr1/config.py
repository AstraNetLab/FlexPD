from dataclasses import dataclass


@dataclass
class AWR1Config:
    model_path: str = "/workspace/llm-stack/FlexPD/checkpoints/scheduler.pt"
    device: str = "cpu"
    top_k: int = 2
    temperature: float = 1.0
    # 模型维度（必须与训练脚本一致）
    state_dim: int = 8
    cand_dim: int = 17
    hidden_dim: int = 64

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return cls()
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})