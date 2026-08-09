# common/utils/token_utils.py
import logging
from typing import List, Dict, Any

def estimate_input_len(
    messages: List[Dict[str, str]],
    method: str = "chars_div_2",
    model_name: str = None,
    tokenizer = None,
) -> int:
    """
    估算输入 token 数量。

    参数:
        messages   : OpenAI 格式消息列表，如 [{"role": "user", "content": "你好"}]
        method     : 估算方式
                     - "chars_div_2": 中文字符数 / 2（粗估，vLLM中文约为1.5-2字符/token）
                     - "chars_div_3": 英文字符数 / 3（粗估，英文约为3-4字符/token）
                     - "chars_div_2_5": 混合估算
                     - "tokenizer": 使用 tokenizer 精确计算（需传入 tokenizer）
        model_name : tokenizer 方式时需要
        tokenizer  : tokenizer 实例（method="tokenizer" 时必需）

    返回:
        估算的 input token 数，至少为 1
    """
    if not messages:
        return 1

    # 拼接所有消息内容
    total_text = ""
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total_text += content

    if not total_text:
        return 1

    # 按不同策略估算
    if method == "tokenizer":
        if tokenizer is None:
            logging.warning("Tokenizer not provided, falling back to chars_div_2")
            return max(1, len(total_text) // 2)
        try:
            tokens = tokenizer.encode(total_text)
            return max(1, len(tokens))
        except Exception as e:
            logging.warning(f"Tokenizer failed: {e}, falling back to chars_div_2")
            return max(1, len(total_text) // 2)

    elif method == "chars_div_2":
        return max(1, len(total_text) // 2)

    elif method == "chars_div_3":
        return max(1, len(total_text) // 3)

    elif method == "chars_div_2_5":
        return max(1, int(len(total_text) / 2.5))

    else:
        # 默认估算
        return max(1, len(total_text) // 2)