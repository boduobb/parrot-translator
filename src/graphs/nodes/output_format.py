"""节点5: 输出格式化节点 - 将翻译结果整理成友好的输出格式"""

import logging
from coze_coding_utils.log.write_log import request_context
from coze_coding_utils.runtime_ctx.context import new_context

logger = logging.getLogger(__name__)


def output_format_node(state) -> dict:
    """
    节点5: 输出格式化
    将所有的分析结果整理成友好的输出格式
    """
    ctx = request_context.get() or new_context(method="output_format")
    logger.info(f"[output_format] 开始格式化输出, ctx.run_id={ctx.run_id}")

    def _safe_get(obj, attr, default=""):
        if obj is None:
            return default
        if hasattr(obj, attr):
            return getattr(obj, attr) or default
        if isinstance(obj, dict):
            return obj.get(attr, default)
        return default

    parsed_sound = state.parsed_sound if hasattr(state, 'parsed_sound') else ""
    judgment = state.judgment if hasattr(state, 'judgment') else None
    translation = state.translation if hasattr(state, 'translation') else None
    features = state.features if hasattr(state, 'features') else None

    emotion = _safe_get(judgment, "emotion", "未知")
    confidence = _safe_get(judgment, "confidence", 0.0)
    intention = _safe_get(judgment, "intention", "")
    reasoning = _safe_get(judgment, "reasoning", "")
    translated_text = _safe_get(translation, "translated_text", "")
    style = _safe_get(translation, "style", "")
    syllables = _safe_get(features, "syllables", [])
    tone = _safe_get(features, "tone_pattern", "")
    length = _safe_get(features, "length_level", "")

    # 构建详细的输出结果
    details_parts = []
    details_parts.append(f"📊 特征分析：音节分解为「{'、'.join(syllables)}」，{length}型叫声，音调{tone}")
    details_parts.append(f"🧠 判断依据：{reasoning}")

    details = "\n".join(details_parts)

    # 构建主输出文本（简洁版）
    if translated_text:
        main_output = f"🦜 鹦鹉说：{translated_text}"
    else:
        main_output = f"🦜 鹦鹉「{parsed_sound}」似乎想说些什么…"

    output = {
        "original_sound": parsed_sound,
        "emotion": emotion,
        "translation": main_output,
        "details": details
    }

    logger.info(f"[output_format] 输出格式化完成: emotion={emotion}")

    return {
        "output": output,
        "error": None
    }