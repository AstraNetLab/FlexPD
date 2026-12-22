import logging
from .algorithm import Algorithm, set_config
from .config import DataConfig


def configure(store, config):
    set_config(store, config)
    _ = Algorithm()


def shutdown():
    try:
        Algorithm().save_now()
    except Exception:
        logging.exception("[Data] shutdown save failed")


__all__ = ["Algorithm", "configure", "shutdown", "DataConfig"]