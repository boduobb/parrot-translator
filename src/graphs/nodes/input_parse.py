"""节点1: 输入解析节点 - 接收并校验用户输入的鹦鹉叫声"""

from coze_coding_utils.log.write_log import request_context
from coze_coding_utils.runtime_ctx.context import new_context
import logging

logger = logging.getLogger(__name__)

# 常见的鹦鹉叫声关键词
PARROT_SOUND_KEYWORDS = [
    "嘎", "咕", "啾", "唧", "喳", "呱", "咯", "嗝",
    "呀", "喂", "哈", "嗷", "呜", "哼", "嘶", "哩",
    "hello", "hi", "bye", "good", "bad", "no", "yes",
    "嘎嘎", "咕咕", "啾啾", "喳喳", "呱呱",
]


def input_parse_node(state) -> dict:
    """
    节点1: 输入解析
    接收用户输入的鹦鹉叫声文本，进行基础校验和格式化
    """
    ctx = request_context.get() or new_context(method="input_parse")
    logger.info(f"[input_parse] 开始解析输入, ctx.run_id={ctx.run_id}")

    # 从 state 中获取输入（Pydantic 模型使用属性访问）
    input_text = state.input_text if hasattr(state, 'input_text') else ""
    if not input_text or not input_text.strip():
        logger.warning("[input_parse] 输入为空")
        return {"error": "请提供鹦鹉的叫声文本，例如：'嘎嘎嘎'、'啾啾啾'"}

    # 清理和标准化输入
    raw = input_text.strip()
    # 如果输入包含引号，去掉引号
    cleaned = raw.strip("\"'「」『』")
    logger.info(f"[input_parse] 原始输入: '{input_text}' -> 清洗后: '{cleaned}'")

    # 基础校验：检查是否包含可能的鹦鹉叫声特征
    has_parrot_like = False
    for kw in PARROT_SOUND_KEYWORDS:
        if kw in cleaned:
            has_parrot_like = True
            break

    # 如果没有任何鹦鹉叫声关键词，但用户输入了普通文本，也允许通过（可能是广义的"鹦鹉语"）
    if not has_parrot_like:
        logger.info(f"[input_parse] 输入'{cleaned}'未匹配到常见鹦鹉叫声关键词，视为广义鹦鹉语")

    return {
        "parsed_sound": cleaned,
        "error": None
    }