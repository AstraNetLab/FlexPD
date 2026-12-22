"""CTS 在线运行指标记录。

两个文件：
  · online_metrics.csv   轻量：用于画曲线（9 列）
  · online_details.pkl   详细：用于事后分析（含原始 state / pool / 网络 / token 数）

详细数据的字段（每条请求）：
  step, timestamp, bucket, strategy, r_base, r_final,

  # 请求侧
  task_id, input_idx, output_idx,
  input_tokens, output_tokens,                    ← 从 identifier 反推
  trace_input_tokens, trace_output_tokens,        ← 客户端反馈的真实值（可能 None）

  # 动作侧
  chosen_i, chosen_j,
  prefill_pool_ids, decode_pool_ids,

  # state (16 维)
  state_vec,

  # 池状态快照
  prefill_loads, decode_loads,
  prefill_flops, decode_membw,

  # 网络快照
  net_latency, net_bandwidth,

  # 元信息
  num_candidates
"""
import os
import csv
import pickle
import time
import logging
from typing import Optional


class OnlineMetrics:
    def __init__(self, log_path: str, flush_every: int = 10,
                 details_path: Optional[str] = None,
                 details_flush_every: int = 100):
        self.log_path = log_path
        self.flush_every = flush_every
        self.details_path = details_path
        self.details_flush_every = details_flush_every
        self.details_buffer = []

        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

        # 主 CSV
        if not os.path.exists(log_path):
            with open(log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "step", "bucket", "strategy",
                    "r_base", "r_final", "buffer_size", "total_updates",
                    "is_sync",
                ])
            logging.info("[CTS-Metrics] created %s", log_path)

        self.buffer_rows = []

    def record(self, step: int, bucket: int, strategy: int,
                r_base: float, r_final: float,
                buffer_size: int = 0, total_updates: int = 0,
                is_sync: bool = False,
                detail: Optional[dict] = None):
        """记录一条主指标 + 可选详细数据。"""
        # 主 CSV
        self.buffer_rows.append([
            time.time(), step, bucket, strategy,
            f"{r_base:.6f}", f"{r_final:.6f}",
            buffer_size, total_updates,
            1 if is_sync else 0,
        ])
        if len(self.buffer_rows) >= self.flush_every:
            self.flush()

        # 详细数据
        if detail is not None and self.details_path:
            detail["timestamp"] = time.time()
            detail["step"] = step
            detail["bucket"] = bucket
            detail["strategy"] = strategy
            detail["r_base"] = r_base
            detail["r_final"] = r_final
            self.details_buffer.append(detail)
            if len(self.details_buffer) >= self.details_flush_every:
                self._flush_details()

    def flush(self):
        if self.buffer_rows:
            try:
                with open(self.log_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerows(self.buffer_rows)
                self.buffer_rows = []
            except Exception as e:
                logging.error("[CTS-Metrics] flush failed: %s", e)
        self._flush_details()

    def _flush_details(self):
        if not self.details_buffer or not self.details_path:
            return
        try:
            os.makedirs(os.path.dirname(self.details_path) or ".", exist_ok=True)
            existing = []
            if os.path.exists(self.details_path):
                try:
                    with open(self.details_path, "rb") as f:
                        existing = pickle.load(f)
                except Exception:
                    existing = []
            existing.extend(self.details_buffer)
            with open(self.details_path, "wb") as f:
                pickle.dump(existing, f)
            self.details_buffer = []
        except Exception as e:
            logging.error("[CTS-Metrics] flush details failed: %s", e)