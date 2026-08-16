# controller/scheduler/drl/__init__.py
"""DRL 调度器模块。

通过 SchedulerService 的 `importlib.import_module("controller.scheduler.drl")`
自动加载 `Algorithm` 类。模块级 `configure(store, config)` 在 lifespan 启动时
被 ControllerService 调用，注入 Store 引用与 DRL 配置。
"""
from controller.scheduler.drl.algorithm import Algorithm, configure, is_configured, shutdown

__all__ = ["Algorithm", "configure", "is_configured", "shutdown"]
