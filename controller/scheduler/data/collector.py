"""数据采集器：完整保存原始数据 + 特征 + 配置 + 客户端反馈。"""
import os
import pickle
import time
import logging
import threading


class DataCollector:
    def __init__(self, config):
        self.config = config
        self.buffer = []
        self.pending = {}
        self.file_idx = 0
        self.rec_in_file = 0
        self.total_saved = 0
        self.lock = threading.Lock()
        os.makedirs(config.save_path, exist_ok=True)
        self._resume()

    def _resume(self):
        files = [f for f in os.listdir(self.config.save_path)
                 if f.startswith("collected_") and f.endswith(".pkl")]
        if files:
            idxs = []
            for f in files:
                try:
                    idxs.append(int(f.split("_")[1].split(".")[0]))
                except Exception:
                    pass
            self.file_idx = (max(idxs) + 1) if idxs else 0
        logging.info(f"[Data] save_path={self.config.save_path}, "
                     f"next_file_idx={self.file_idx}")

    def record_decision(self, task, pp, dp, ns, i, j,
                        strategy_name, features=None):
        ident = task.identifier
        rec = {
            "sample_id": getattr(task, "task_id", 0),
            "timestamp": time.time(),
            "task_id": getattr(task, "task_id", 0),
            "user_ip": task.user_ip,
            "identifier": {
                "input_idx": int(ident.input_idx),
                "output_idx": int(ident.output_idx),
                "region": int(getattr(ident, "loc1", 0)),
                "ttft_level": int(getattr(ident, "ttft_level", 0)),
                "tpot_level": int(getattr(ident, "tpot_level", 0)),
                "task_bit": int(getattr(ident, "task_bit", 0)),
                "model_series": int(getattr(ident, "model_series", 0)),
                "model_version": int(getattr(ident, "model_version", 0)),
                "loc1": int(getattr(ident, "loc1", 0)),
                "loc2": int(getattr(ident, "loc2", 0)),
                "session_id": int(getattr(ident, "session_id", 0)),
                "identifier_hex": getattr(task, "identifier_hex", ""),
            },
            "prefill_pools": [self._pool(p) for p in pp],
            "decode_pools": [self._pool(d) for d in dp],
            "network_states": self._net(ns),
            "collector_name": strategy_name,
            "action": {
                "i": int(i), "j": int(j),
                "prefill_pool_id": pp[i].pool_id,
                "decode_pool_id": dp[j].pool_id,
            },
            "features": features or {},
            "config_snapshot": self._config_snapshot(strategy_name),
            "timing": {
                "decision_start_ts": time.time(),
                "decision_end_ts": None,
            },
            "ttft": None, "tpot": None,
            "input_tokens": None, "output_tokens": None,
            "client_meta": {},
        }
        with self.lock:
            self.pending[task.user_ip] = rec

    def mark_decision_end(self, user_ip):
        with self.lock:
            rec = self.pending.get(user_ip)
            if rec is not None:
                rec["timing"]["decision_end_ts"] = time.time()

    def complete(self, user_ip, ttft, tpot, extra=None):
        with self.lock:
            rec = self.pending.pop(user_ip, None)
        if rec is None:
            return
        rec["ttft"] = float(ttft) if ttft is not None else 999.0
        rec["tpot"] = float(tpot) if tpot is not None else 999.0

        if extra:
            rec["input_tokens"] = extra.get("trace_input_tokens")
            rec["output_tokens"] = extra.get("trace_output_tokens")

            # ★ 请求/批次信息单独存到顶层，方便后续过滤
            rec["query_id"] = extra.get("query_id")
            rec["round_id"] = extra.get("round_id")
            rec["prompt_num"] = extra.get("prompt_num")
            rec["current_qps"] = extra.get("current_qps")

            rec["client_meta"] = {
                "trace_input_tokens": extra.get("trace_input_tokens"),
                "trace_output_tokens": extra.get("trace_output_tokens"),
                "current_qps": extra.get("current_qps"),
                "query_id": extra.get("query_id"),
                "round_id": extra.get("round_id"),
                "prompt_num": extra.get("prompt_num"),
                "status": extra.get("status"),
                "e2e_s": extra.get("e2e_s"),
                "stage_build_s": extra.get("stage_build_s"),
                "stage_controller_s": extra.get("stage_controller_s"),
                "stage_prefill_s": extra.get("stage_prefill_s"),
                "stage_other_s": extra.get("stage_other_s"),
                "num_output_tokens": extra.get("num_output_tokens"),
                "error": extra.get("error"),
                "raw_extra": extra.get("extra_meta"),
            }

        with self.lock:
            self.buffer.append(rec)
            need_flush = len(self.buffer) >= self.config.save_every
        if need_flush:
            self.flush()

    def flush(self):
        with self.lock:
            if not self.buffer:
                return
            buf = self.buffer
            self.buffer = []
        idx = 0
        while idx < len(buf):
            room = self.config.max_per_file - self.rec_in_file
            if room <= 0:
                self.file_idx += 1
                self.rec_in_file = 0
                room = self.config.max_per_file
            chunk = buf[idx: idx + room]
            self._write_chunk(chunk)
            idx += room
            self.rec_in_file += len(chunk)
            self.total_saved += len(chunk)
        logging.info(f"[Data] flushed, total_saved={self.total_saved}")

    def _write_chunk(self, chunk):
        fp = os.path.join(self.config.save_path,
                          f"collected_{self.file_idx:04d}.pkl")
        existing = []
        if os.path.exists(fp):
            try:
                with open(fp, "rb") as f:
                    existing = pickle.load(f)
            except Exception:
                existing = []
        existing.extend(chunk)
        with open(fp, "wb") as f:
            pickle.dump(existing, f)
        logging.info(f"[Data] wrote {len(chunk)} -> {fp} (total {len(existing)})")

    def _pool(self, p):
        return {
            "pool_id": p.pool_id,
            "pool_type": p.pool_type.value if hasattr(p.pool_type, "value") else str(p.pool_type),
            "ip": p.ip, "port": p.port,
            "instance_count": p.instance_count,
            "flops": float(p.flops), "mem_bw": float(p.mem_bw),
            "compute_load": float(p.compute_load),
            "nic_load": float(p.nic_load),
            "model_name": p.model_name,
            "region": p.region,
            "nic_bandwidth": float(p.nic_bandwidth),
            "last_heartbeat": float(getattr(p, "last_heartbeat", 0)),
        }

    def _net(self, ns):
        out = []
        for (pid_p, pid_d), s in ns.items():
            out.append({
                "prefill_pool_id": int(pid_p),
                "decode_pool_id": int(pid_d),
                "latency": float(s.latency) if s.latency is not None else 100.0,
                "bandwidth": float(s.bandwidth) if s.bandwidth is not None else 1.0,
            })
        return out

    def _config_snapshot(self, strategy_name):
        preset = None
        weight_mode = "n/a"
        if "fitness" in strategy_name:
            weight_mode = "time_based" if "time_based" in strategy_name else "fixed"
            if strategy_name in ("fitness_uniform", "fitness_hand_tuned",
                                  "fitness_match_heavy", "fitness_load_heavy",
                                  "fitness_net_heavy", "fitness_compute_heavy",
                                  "fitness_sample"):
                preset = strategy_name.replace("fitness_", "")
                if preset == "sample":
                    preset = "hand_tuned"
        return {
            "collector_name": strategy_name,
            "top_k": int(getattr(self.config, "top_k", 1)),   # ★ 新增
            "save_every": self.config.save_every,
            "max_per_file": self.config.max_per_file,
            "ttft_slo": self.config.ttft_slo,
            "tpot_slo": self.config.tpot_slo,
            "seed": self.config.seed,
            "weight_mode": weight_mode,
            "preset": preset,
            "code_version": "v1.1",
            "experiment_tag": getattr(self.config, "experiment_tag", "default"),
        }