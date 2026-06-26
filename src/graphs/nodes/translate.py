"""节点4: 翻译节点 - 根据情绪判断结果将鹦鹉语翻译成人类语言"""

import json
import logging
from coze_coding_utils.log.write_log import request_context
from coze_coding_utils.runtime_ctx.context import new_context
from coze_coding_dev_sdk import LLMClient
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)

TRANSLATE_SYSTEM_PROMPT = """# 角色定义
你是鹦鹉语翻译官，专门将鹦鹉的叫声翻译成人类能听懂的语言。

# 任务目标
根据鹦鹉叫声的分析结果（情绪、意图等），生成富有创意的"翻译"文本。

# 翻译风格
请使用拟人化的第一人称表达，模拟鹦鹉的"心声"。翻译要生动有趣，符合鹦鹉的性格特点。

# 输出格式
必须严格按照以下JSON格式输出，不要包含其他内容：
{
    "translated_text": "翻译后的拟人化文本",
    "style": "直译" 或 "意译" 或 "拟人"
}
"""


def translate_node(state) -> dict:
    """
    节点4: 翻译节点
    根据大模型判断的情绪和意图，将鹦鹉语翻译成人类语言
    """
    ctx = request_context.get() or new_context(method="translate")
    logger.info(f"[translate] 开始翻译, ctx.run_id={ctx.run_id}")

    parsed_sound = state.parsed_sound if hasattr(state, 'parsed_sound') else ""

    # 兼容 Pydantic 模型和字典
    def _safe_get(obj, attr, default=""):
        if obj is None:
            return default
        if hasattr(obj, attr):
            return getattr(obj, attr) or default
        if isinstance(obj, dict):
            return obj.get(attr, default)
        return default

    judgment = state.judgment if hasattr(state, 'judgment') else None
    features = state.features if hasattr(state, 'features') else None

    if not parsed_sound:
        return {"error": "缺少鹦鹉叫声输入，无法翻译"}

    emotion = _safe_get(judgment, "emotion", "未知")
    intention = _safe_get(judgment, "intention", "")
    reasoning = _safe_get(judgment, "reasoning", "")
    tone = _safe_get(features, "tone_pattern", "平缓")

    # 构建翻译上下文
    translate_input = f"""请翻译以下鹦鹉叫声：

【叫声原文】{parsed_sound}
【情绪状态】{emotion}
【表达意图】{intention}
【音调模式】{tone}
【判断依据】{reasoning}

请根据以上信息，将这段鹦鹉叫声翻译成人类语言。要求生动有趣，拟人化表达。"""

    try:
        client = LLMClient(ctx=ctx)

        messages = [
            SystemMessage(content=TRANSLATE_SYSTEM_PROMPT),
            HumanMessage(content=translate_input)
        ]

        logger.info(f"[translate] 调用大模型翻译鹦鹉语")
        response = client.invoke(
            messages=messages,
            temperature=0.7,
            max_completion_tokens=1024
        )

        # 解析响应
        content = response.content
        if isinstance(content, list):
            text_parts = [
                item.get("text", "") for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            result_text = " ".join(text_parts)
        else:
            result_text = str(content)

        logger.info(f"[translate] 大模型返回: {result_text[:200]}")

        # 尝试提取 JSON
        import re
        try:
            translation = json.loads(result_text)
        except json.JSONDecodeError:
            json_match = re.search(r'\{[^{}]*\}', result_text, re.DOTALL)
            if json_match:
                translation = json.loads(json_match.group())
            else:
                # 如果无法解析JSON，直接用原文作为翻译
                translation = {
                    "translated_text": result_text.strip(),
                    "style": "拟人"
                }

        translated = translation.get("translated_text", "")
        style = translation.get("style", "拟人")

        # 如果翻译为空，使用兜底翻译
        if not translated:
            translated = _fallback_translate(parsed_sound, emotion, intention)

        logger.info(f"[translate] 翻译完成: style={style}, text={translated[:100]}")

        return {
            "translation": {
                "translated_text": translated,
                "style": style
            },
            "error": None
        }

    except Exception as e:
        logger.error(f"[translate] 翻译失败: {str(e)}")
        # 兜底翻译
        fallback = _fallback_translate(parsed_sound, emotion, intention)
        return {
            "translation": {
                "translated_text": fallback,
                "style": "拟人"
            },
            "error": None
        }


def _fallback_translate(sound: str, emotion: str, intention: str) -> str:
    """兜底翻译 - 当大模型调用失败时使用"""
    templates = {
        "开心": f"「{sound}」嘿嘿嘿！今天心情超好，阳光明媚，我想唱歌！",
        "兴奋": f"「{sound}」哇！快来看我！我超兴奋的！有好玩的事情要发生啦！",
        "饥饿": f"「{sound}」肚子饿了…有没有好吃的？我的零食在哪里？",
        "警觉": f"「{sound}」注意！有情况！我好像听到了什么奇怪的声音！",
        "难过": f"「{sound}」呜呜…今天有点不开心，想要有人陪我玩…",
        "求偶": f"「{sound}」嗨～对面的朋友，你看我帅不帅？交个朋友呗！",
        "模仿": f"「{sound}」我学得像不像？我可是模仿天才！",
        "不满": f"「{sound}」哼！我不高兴！为什么不理我？快关注我！",
        "平静": f"「{sound}」嗯…今天天气不错，我就安静地待一会儿。",
    }
    return templates.get(emotion, f"「{sound}」你好呀！我是小鹦鹉，我有话想对你说~")