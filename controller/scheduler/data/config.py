from dataclasses import dataclass


@dataclass
class DataConfig:
    collector_name: str = "fitness_hand_tuned"
    save_path: str = "./collected"
    save_every: int = 500
    max_per_file: int = 5000
    ttft_slo: float = 6.0
    tpot_slo: float = 20.0
    seed: int = 42
    experiment_tag: str = "default"
    # ★ 新增：Top-K 采样
    # 1 = argmax（默认）；>1 = top-k 里随机；>= M*N = 全部随机
    top_k: int = 1
    verbose: bool = True

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return cls()
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})