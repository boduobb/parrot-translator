"""翻译鹦鹉说话 - LangGraph 图定义
包含5个节点：输入解析 -> 特征提取 -> 大模型判断 -> 翻译 -> 输出格式化
"""

import logging
from langgraph.graph import StateGraph, END
from graphs.state import ParrotTranslateState
from graphs.nodes import (
    input_parse_node,
    sound_feature_node,
    llm_judge_node,
    translate_node,
    output_format_node,
)

logger = logging.getLogger(__name__)


def build_graph():
    """
    构建翻译鹦鹉说话的 LangGraph
    
    节点1: input_parse  - 输入解析，校验和清理鹦鹉叫声文本
    节点2: sound_feature - 声音特征提取，分析音调、重复、长度等特征
    节点3: llm_judge    - 大模型判断，分析鹦鹉情绪与意图（大模型节点）
    节点4: translate    - 翻译生成，将鹦鹉语翻译成人类语言
    节点5: output_format - 输出格式化，整理最终结果
    """
    # 使用 Pydantic 模型作为状态 schema
    workflow = StateGraph(ParrotTranslateState)

    # 添加5个节点
    workflow.add_node("input_parse", input_parse_node)
    workflow.add_node("sound_feature", sound_feature_node)
    workflow.add_node("llm_judge", llm_judge_node)
    workflow.add_node("translate", translate_node)
    workflow.add_node("output_format", output_format_node)

    # 设置入口点
    workflow.set_entry_point("input_parse")

    # 连接节点（串行）
    workflow.add_edge("input_parse", "sound_feature")
    workflow.add_edge("sound_feature", "llm_judge")
    workflow.add_edge("llm_judge", "translate")
    workflow.add_edge("translate", "output_format")
    workflow.add_edge("output_format", END)

    # 编译图
    graph = workflow.compile()

    logger.info("翻译鹦鹉说话 Graph 构建完成 (5个节点)")
    return graph


graph = build_graph()