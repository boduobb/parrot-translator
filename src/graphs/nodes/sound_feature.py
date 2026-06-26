"""节点2: 声音特征提取节点 - 分析鹦鹉叫声的音频特征模式"""

import re
import logging
from collections import Counter
from coze_coding_utils.log.write_log import request_context
from coze_coding_utils.runtime_ctx.context import new_context

logger = logging.getLogger(__name__)

# 常见鹦鹉叫声音节分类
SHORT_SOUNDS = {"嘎", "咕", "啾", "唧", "喳", "呱", "咯", "嗝", "呀", "喂", "哈", "嗷", "呜", "哼", "嘶", "哩"}
LONG_SOUNDS = {"嘎嘎", "咕咕", "啾啾", "喳喳", "呱呱"}

# 英文类音节
EN_SOUNDS = {"hello", "hi", "bye", "good", "bad", "no", "yes", "hey", "oh", "ah"}


def _split_syllables(text: str) -> list[str]:
    """将鹦鹉叫声拆分为音节列表"""
    # 先尝试按标点或空格拆分
    parts = re.split(r'[，,。.!！？?、\s]+', text)
    syllables = []
    for part in parts:
        if not part:
            continue
        # 对每个部分，尝试按连续相同字符拆分（如"嘎嘎嘎" -> ["嘎","嘎","嘎"]）
        # 或者按常见双音节词拆分
        i = 0
        while i < len(part):
            # 尝试匹配双音节
            if i + 1 < len(part) and part[i:i+2] in LONG_SOUNDS:
                syllables.append(part[i:i+2])
                i += 2
            elif part[i] in SHORT_SOUNDS or part[i] in EN_SOUNDS or part[i].isalpha():
                syllables.append(part[i])
                i += 1
            else:
                # 其他字符单独作为一个音节
                syllables.append(part[i])
                i += 1
    return syllables


def _detect_repetition(syllables: list[str]) -> int:
    """检测叫声的重复模式次数"""
    if not syllables:
        return 0
    # 统计相同音节连续出现的最大次数
    max_repeat = 1
    current = 1
    for i in range(1, len(syllables)):
        if syllables[i] == syllables[i-1]:
            current += 1
            max_repeat = max(max_repeat, current)
        else:
            current = 1
    return max_repeat


def _detect_tone_pattern(syllables: list[str], text: str) -> str:
    """分析音调模式"""
    # 检测感叹号/问号等标点
    has_exclamation = "!" in text or "！" in text
    has_question = "?" in text or "？" in text
    has_ellipsis = "..." in text or "……" in text

    if has_exclamation and has_question:
        return "急促起伏"
    elif has_exclamation:
        return "急促高昂"
    elif has_question:
        return "上扬疑问"
    elif has_ellipsis:
        return "平缓拖长"

    # 基于音节数量判断
    if len(syllables) <= 2:
        return "短促简洁"
    elif len(syllables) <= 4:
        return "平缓节奏"
    else:
        return "连续急促"


def _detect_length_level(syllables: list[str]) -> str:
    """判断叫声长度"""
    count = len(syllables)
    if count <= 1:
        return "短促"
    elif count <= 3:
        return "中等"
    else:
        return "持续"


def _detect_has_english(text: str) -> bool:
    """检测是否包含英文/人类语言模仿"""
    return bool(re.search(r'[a-zA-Z]+', text))


def sound_feature_node(state) -> dict:
    """
    节点2: 声音特征提取
    分析鹦鹉叫声的音频特征模式
    """
    ctx = request_context.get() or new_context(method="sound_feature")
    logger.info(f"[sound_feature] 开始提取叫声特征, ctx.run_id={ctx.run_id}")

    parsed_sound = state.parsed_sound if hasattr(state, 'parsed_sound') else ""
    if not parsed_sound:
        return {"error": "缺少有效的鹦鹉叫声输入"}

    # 1. 分解音节
    syllables = _split_syllables(parsed_sound)
    logger.info(f"[sound_feature] 音节分解: {syllables}")

    # 2. 检测重复次数
    repetition_count = _detect_repetition(syllables)
    logger.info(f"[sound_feature] 重复次数: {repetition_count}")

    # 3. 检测音调模式
    tone_pattern = _detect_tone_pattern(syllables, parsed_sound)
    logger.info(f"[sound_feature] 音调模式: {tone_pattern}")

    # 4. 判断长度
    length_level = _detect_length_level(syllables)
    logger.info(f"[sound_feature] 叫声长度: {length_level}")

    # 5. 检测是否含英文/人语模仿
    has_english = _detect_has_english(parsed_sound)

    features = {
        "syllables": syllables,
        "repetition_count": repetition_count,
        "tone_pattern": tone_pattern,
        "length_level": length_level,
        "has_english": has_english
    }

    logger.info(f"[sound_feature] 特征提取完成: {features}")

    # 只更新 features 字段，其余字段保持原样
    return {
        "features": features,
        "error": None
    }