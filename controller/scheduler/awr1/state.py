"""AWR1 模块级全局状态（与 awr/state.py 同构）。"""

_store = None
_config = None


def set_state(store, config):
    global _store, _config
    _store = store
    _config = config


def get_store():
    return _store


def get_config():
    return _config