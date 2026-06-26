"""节点3: 大模型判断节点 - 使用LLM分析鹦鹉叫声的情绪与意图"""

import json
import logging
from coze_coding_dev_sdk import LLMClient
from coze_coding_utils.log.write_log import request_context
from coze_coding_utils.runtime_ctx.context import new_context
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)

# 鹦鹉叫声分析系统提示词
SYSTEM_PROMPT = """# 角色定义
你是世界顶级的鹦鹉语言学专家，精通所有鹦鹉品种的叫声语言和情绪表达。
你的任务是分析用户提供的鹦鹉叫声文本，判断鹦鹉的情绪状态、意图和可能的原因。

# 任务目标
根据鹦鹉叫声的文本描述，分析鹦鹉的情绪、意图，并给出专业判断依据。

# 分析维度
1. 情绪状态：判断鹦鹉的主要情绪（开心、兴奋、饥饿、警觉、难过、求偶、模仿、不满、平静）
2. 置信度：给出判断的置信度分数（0.0-1.0）
3. 意图：鹦鹉通过这个叫声想表达什么
4. 推理依据：说明你做出判断的具体依据

# 输出格式
必须严格按照以下JSON格式输出，不要包含其他内容：
{
    "emotion": "情绪名称",
    "confidence": 0.0-1.0之间的数字,
    "intention": "意图描述",
    "reasoning": "推理依据"
}

# 注意事项
- 叫声"嘎嘎嘎"通常表示兴奋或打招呼
- 叫声"咕咕咕"通常表示满足或舒适
- 叫声"啾啾"通常表示友好或好奇
- 重复次数多的叫声通常表示情绪强烈
- 急促的叫声通常表示警觉或兴奋
- 平缓的叫声通常表示满足或舒适
"""


def llm_judge_node(state) -> dict:
    """
    节点3: 大模型判断
    使用LLM分析鹦鹉叫声的情绪与意图
    """
    ctx = request_context.get() or new_context(method="llm_judge")
    logger.info(f"[llm_judge] 开始大模型判断, ctx.run_id={ctx.run_id}")

    parsed_sound = state.parsed_sound if hasattr(state, 'parsed_sound') else ""
    features = state.features if hasattr(state, 'features') else None

    if not parsed_sound:
        return {"error": "缺少有效的鹦鹉叫声输入，无法进行判断"}

    # 构建输入给大模型的分析内容（兼容 Pydantic 模型和字典）
    if features is None:
        syllables, repetition, tone, length = [], 0, "", ""
    elif hasattr(features, 'syllables'):
        syllables = features.syllables or []
        repetition = features.repetition_count or 0
        tone = features.tone_pattern or ""
        length = features.length_level or ""
    else:
        syllables = features.get("syllables", []) if isinstance(features, dict) else []
        repetition = features.get("repetition_count", 0) if isinstance(features, (dict,)) else 0
        tone = features.get("tone_pattern", "") if isinstance(features, (dict,)) else ""
        length = features.get("length_level", "") if isinstance(features, (dict,)) else ""

    analysis_input = f"""请分析以下鹦鹉叫声：

【叫声原文】{parsed_sound}
【音节分解】{'、'.join(syllables) if syllables else '无'}
【重复次数】{repetition}次
【音调模式】{tone}
【叫声长度】{length}

请根据以上信息，判断鹦鹉的情绪状态和意图。"""

    try:
        client = LLMClient(ctx=ctx)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=analysis_input)
        ]

        logger.info(f"[llm_judge] 调用大模型分析鹦鹉叫声: '{parsed_sound}'")
        response = client.invoke(
            messages=messages,
            temperature=0.3,
            max_completion_tokens=1024
        )

        # 解析响应内容
        content = response.content
        if isinstance(content, list):
            text_parts = [
                item.get("text", "") for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            result_text = " ".join(text_parts)
        else:
            result_text = str(content)

        logger.info(f"[llm_judge] 大模型返回: {result_text[:200]}")

        # 尝试提取 JSON
        try:
            # 尝试直接解析
            judgment = json.loads(result_text)
        except json.JSONDecodeError:
            # 尝试从文本中提取 JSON 块
            import re
            json_match = re.search(r'\{[^{}]*\}', result_text, re.DOTALL)
            if json_match:
                judgment = json.loads(json_match.group())
            else:
                logger.error(f"[llm_judge] 无法从大模型响应中解析JSON: {result_text}")
                judgment = {
                    "emotion": "未知",
                    "confidence": 0.0,
                    "intention": "无法判断",
                    "reasoning": "大模型返回格式异常"
                }

        judgment_result = {
            "emotion": judgment.get("emotion", "未知"),
            "confidence": judgment.get("confidence", 0.0),
            "intention": judgment.get("intention", ""),
            "reasoning": judgment.get("reasoning", "")
        }

        logger.info(f"[llm_judge] 判断结果: 情绪={judgment_result['emotion']}, "
                     f"置信度={judgment_result['confidence']}, "
                     f"意图={judgment_result['intention']}")

        return {
            "judgment": judgment_result,
            "error": None
        }

    except Exception as e:
        logger.error(f"[llm_judge] 大模型调用失败: {str(e)}")
        return {
            "judgment": {
                "emotion": "未知",
                "confidence": 0.0,
                "intention": f"分析异常: {str(e)}",
                "reasoning": "大模型服务调用失败"
            },
            "error": None  # 不阻断流程，使用兜底判断
        }