# common/utils/config_loader.py
import yaml
from typing import Any, Dict


class Config:
    """
    支持属性访问的配置对象，可嵌套。
    用法：
        cfg = Config({'a': 1, 'b': {'c': 2}})
        cfg.a          # 1
        cfg.b.c        # 2
        cfg.get('x', 3) # 3
    """
    def __init__(self, data: Dict[str, Any]):
        self._data = data
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def __getattr__(self, name):
        if name in self._data:
            return self._data[name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def get(self, key, default=None):
        return self._data.get(key, default)


def load_config(yaml_path: str) -> Config:
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return Config(data)
