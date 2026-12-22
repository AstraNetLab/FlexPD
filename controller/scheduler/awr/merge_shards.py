"""分片数据合并脚本。

用途
----
多次运行采集后，每次运行都会各自生成一套从 collected_0000.pkl 开始编号的
分片文件，放在不同文件夹里，文件名互相重复，无法直接一起训练。
本脚本把多个文件夹里的分片【复制】到一个 merge 文件夹，并统一重新编号：

    run_a/collected_0000.pkl  ─┐
    run_a/collected_0001.pkl   │
    run_b/collected_0000.pkl   ├─►  merge/collected_0000.pkl
    run_b/collected_0001.pkl   │    merge/collected_0001.pkl
    run_c/collected_0000.pkl  ─┘    merge/collected_0002.pkl
                                    merge/collected_0003.pkl
                                    merge/collected_0004.pkl

注意：
  - 只【复制】不删除源文件，原始数据保持不动。
  - 合并顺序 = SOURCE_DIRS 列表顺序（自动扫描时按文件夹名字典序），
    每个文件夹内部按分片编号从小到大。
  - 训练不依赖分片顺序（训练时会打乱），所以合并顺序不影响结果。
  - 每条记录内部的 batch_id 字段仍保留它被采集时的原始批次号，
    不影响训练，仅在日志的 Batch breakdown 统计里会看到重复编号。

用法（在【项目根目录】下运行，不需要任何命令行参数）：
    python -m controller.scheduler.awr.merge_shards

所有路径都在下方「配置区」修改。建议先把 DRY_RUN 设为 True 预览一遍，
确认 "源文件 -> 目标文件" 的映射无误后再改成 False 正式执行。
"""
import os
import re
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

# 添加项目根到 path
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ============================================================================
# =========================== 配置区（改这里）================================
# ============================================================================

# ----------------------------------------------------------------------------
# 源文件夹：两种填法二选一
# ----------------------------------------------------------------------------
# 填法 A（推荐，最明确）：直接列出每个采集结果文件夹。
# 路径相对于运行时的工作目录（在项目根目录运行时就是相对于项目根）。
# 列表中的先后顺序就是合并顺序。例如：
#   SOURCE_DIRS = [
#       "entrypoints/data/awr/run1",
#       "entrypoints/data/awr/run2",
#       "entrypoints/data/awr/run3",
#   ]
SOURCE_DIRS: List[str] = [
    # "entrypoints/data/awr/run1",
    # "entrypoints/data/awr/run2",
]

# 填法 B：SOURCE_DIRS 留空（[]）时，自动扫描 SOURCE_PARENT 下的【直接子文件夹】，
# 凡是子文件夹里含有符合 "<前缀>_编号.pkl" 的分片，就按文件夹名字典序纳入合并。
# 例如 SOURCE_PARENT = "entrypoints/data/awr" 时，会自动找到：
#   entrypoints/data/awr/run1/、entrypoints/data/awr/run2/ ...
# 如果你的几次采集结果是 entrypoints/data 下的平级文件夹（awr1、awr2 ...），
# 把这里改成 "entrypoints/data" 即可。
# OUTPUT_DIR 会被自动排除，不会把 merge 结果再扫进去。
SOURCE_PARENT = "entrypoints/data/awr"

# ----------------------------------------------------------------------------
# 输出文件夹与文件名
# ----------------------------------------------------------------------------
OUTPUT_DIR = "entrypoints/data/awr/merge"
"""合并结果的输出文件夹，不存在会自动创建。"""

SHARD_PREFIX = "collected"
"""分片文件名前缀。
真实采集数据是 "collected"（匹配 collected_0000.pkl）；
若要合并 mock 数据改成 "mock"。
不符合 "<前缀>_数字.pkl" 规则的文件会被忽略（并在日志中提示数量）。
"""

# ----------------------------------------------------------------------------
# 安全开关
# ----------------------------------------------------------------------------
DRY_RUN = True
"""True  = 只打印合并计划（谁复制成谁），不创建文件夹、不复制任何文件。
False = 正式执行复制。
建议第一次先保持 True 看一遍映射，确认无误后再改 False。
"""

OVERWRITE = False
"""目标文件已存在时的处理：
False（默认）= 直接报错退出，避免覆盖已有合并结果；
True         = 覆盖。
"""

VERIFY_PICKLE = False
"""复制后是否逐个 pickle.load 校验文件可正常反序列化。
默认关闭：10 万条的分片加载很慢且占内存，正常拷文件不会损坏，无需校验。
仅当怀疑文件在传输中损坏时再临时打开。
"""

# ============================================================================
# ========================= 配置区结束 ========================================
# ============================================================================


# 匹配 "<前缀>_<数字>.pkl"，捕获数字部分用于排序
def _shard_pattern() -> "re.Pattern":
    return re.compile(r"^" + re.escape(SHARD_PREFIX) + r"_(\d+)\.pkl$")


def _resolve_source_dirs() -> List[Path]:
    """根据配置区得到参与合并的源文件夹列表（已按规则排序、去重）。"""
    if SOURCE_DIRS:
        # 填法 A：使用显式列表，保留用户给定的先后顺序
        dirs = [Path(p) for p in SOURCE_DIRS]
    else:
        # 填法 B：自动扫描 SOURCE_PARENT 的直接子文件夹，按名字典序
        parent = Path(SOURCE_PARENT)
        if not parent.is_dir():
            raise FileNotFoundError(
                "SOURCE_PARENT 不是文件夹或不存在: {}".format(parent)
            )
        dirs = sorted(
            (p for p in parent.iterdir() if p.is_dir()),
            key=lambda p: p.name,
        )

    # 排除输出文件夹自身，去重，并检查存在性
    out_resolved = Path(OUTPUT_DIR).resolve()
    result = []
    seen = set()
    for d in dirs:
        if not d.is_dir():
            print("[跳过] 源文件夹不存在: {}".format(d))
            continue
        if d.resolve() == out_resolved:
            print("[排除] 输出文件夹不作为源: {}".format(d))
            continue
        key = str(d.resolve())
        if key in seen:
            continue
        seen.add(key)
        result.append(d)
    return result


def _collect_shards(dirs: List[Path]) -> List[Tuple[Path, str]]:
    """扫描所有源文件夹，返回 (源文件路径, 所属文件夹名) 的有序列表。"""
    pattern = _shard_pattern()
    planned: List[Tuple[Path, str]] = []
    ignored_pkl = 0

    for d in dirs:
        files = []
        for entry in os.listdir(str(d)):
            full = d / entry
            if not full.is_file():
                continue
            m = pattern.match(entry)
            if m:
                # 用编号整数排序，避免 0,1,10,2 的字典序问题
                files.append((int(m.group(1)), full))
            elif entry.endswith(".pkl"):
                ignored_pkl += 1
        files.sort(key=lambda x: x[0])
        for _, full in files:
            planned.append((full, d.name))

    if ignored_pkl > 0:
        print("[提示] 有 {} 个 .pkl 文件不符合 {}/{}_数字.pkl 规则，已忽略"
              .format(ignored_pkl, SHARD_PREFIX, SHARD_PREFIX))
    return planned


def main():
    print("=" * 70)
    print("AWR 分片合并（{}）".format("DRY_RUN 预览" if DRY_RUN else "正式执行"))
    print("=" * 70)

    dirs = _resolve_source_dirs()
    if not dirs:
        print("没有找到任何源文件夹，请检查配置区的 SOURCE_DIRS / SOURCE_PARENT")
        return

    print("参与合并的源文件夹（共 {} 个，按此顺序）:".format(len(dirs)))
    for d in dirs:
        print("  - {}".format(d))

    planned = _collect_shards(dirs)
    if not planned:
        print("没有在源文件夹里找到 {} / {}_数字.pkl 分片，请检查 SHARD_PREFIX"
              .format(SHARD_PREFIX, SHARD_PREFIX))
        return

    # 编号宽度：至少 4 位（与采集端 _0000 风格一致），分片太多时自动加宽
    width = max(4, len(str(len(planned) - 1)))
    out_dir = Path(OUTPUT_DIR)

    print("-" * 70)
    print("合并计划：共 {} 个分片 -> {}".format(len(planned), out_dir))
    print("-" * 70)

    targets = []
    for new_idx, (src, folder_name) in enumerate(planned):
        new_name = "{}_{:0{w}d}.pkl".format(SHARD_PREFIX, new_idx, w=width)
        dst = out_dir / new_name
        targets.append(dst)
        print("  [{:<12}] {} -> {}".format(folder_name, src.name, new_name))

    # 冲突检查（仅正式执行时才拦截；DRY_RUN 只是预览，不受已有文件影响）
    conflicts = [t for t in targets if t.exists()]
    if conflicts and not DRY_RUN and not OVERWRITE:
        print("-" * 70)
        print("[中止] 输出文件夹中已存在 {} 个同名文件（共需写入 {} 个）。".format(
            len(conflicts), len(targets)))
        print("       如需覆盖请把配置区 OVERWRITE 改为 True；")
        print("       或换一个空的 OUTPUT_DIR（推荐，比如 merge2）。")
        for t in conflicts[:5]:
            print("         已存在: {}".format(t))
        return

    if DRY_RUN:
        print("-" * 70)
        print("DRY_RUN=True，未做任何改动。确认计划无误后把 DRY_RUN 改为 False 再运行。")
        return

    # 正式复制
    os.makedirs(str(out_dir), exist_ok=True)
    done = 0
    for src, dst in zip([p[0] for p in planned], targets):
        shutil.copy2(str(src), str(dst))  # copy2 保留文件修改时间等元信息
        done += 1
        if VERIFY_PICKLE:
            import pickle
            with open(str(dst), "rb") as f:
                records = pickle.load(f)
            print("  校验通过: {} ({} 条记录)".format(dst.name, len(records)))

    print("-" * 70)
    print("完成：已复制 {} 个分片到 {}".format(done, out_dir))
    print("训练时把 offline_train.py 顶部 DATA_PATH 设为：")
    print('    DATA_PATH = "{}/{}.pkl"'.format(OUTPUT_DIR, SHARD_PREFIX))
    print("（该基础文件本身不存在，训练脚本会自动合并 {}_*.pkl 全部分片）".format(
        SHARD_PREFIX))


if __name__ == "__main__":
    main()
