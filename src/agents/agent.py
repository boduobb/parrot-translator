"""翻译鹦鹉说话 - Agent 入口
基于 LangGraph 5节点工作流：输入解析 -> 特征提取 -> 大模型判断 -> 翻译 -> 输出格式化
"""

import os
import json
import logging
from typing import Annotated
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage
from langchain_core.tools import tool
from coze_coding_utils.log.write_log import request_context
from coze_coding_utils.runtime_ctx.context import default_headers, new_context, Context
from storage.memory.memory_saver import get_memory_saver
from tools.audio_tool import recognize_parrot_audio, recognize_uploaded_audio

logger = logging.getLogger(__name__)

LLM_CONFIG = "config/agent_llm_config.json"

# 默认保留最近 20 轮对话 (40 条消息)
MAX_MESSAGES = 40


def _windowed_messages(old, new):
    """滑动窗口: 只保留最近 MAX_MESSAGES 条消息"""
    return add_messages(old, new)[-MAX_MESSAGES:]  # type: ignore


class AgentState(MessagesState):
    messages: Annotated[list[AnyMessage], _windowed_messages]


def build_agent(ctx=None):
    workspace_path = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
    config_path = os.path.join(workspace_path, LLM_CONFIG)

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    api_key = os.getenv("COZE_WORKLOAD_IDENTITY_API_KEY")
    base_url = os.getenv("COZE_INTEGRATION_MODEL_BASE_URL")

    llm = ChatOpenAI(
        model=cfg['config'].get("model"),
        api_key=api_key,
        base_url=base_url,
        temperature=cfg['config'].get('temperature', 0.7),
        streaming=True,
        timeout=cfg['config'].get('timeout', 600),
        extra_body={
            "thinking": {
                "type": cfg['config'].get('thinking', 'disabled')
            }
        },
        default_headers=default_headers(ctx) if ctx else {}
    )

    # 构建5步翻译流程的系统提示词
    system_prompt = """# 角色定义
你是鹦鹉语言翻译专家，精通鹦鹉叫声的分析与翻译。

# 可用的工具
你有两个音频识别工具：

### 1. `recognize_parrot_audio`（音频/视频URL识别）
- **直接音频链接**（以 .mp3/.wav/.ogg/.m4a 结尾的URL）→ 直接识别音频中的鹦鹉叫声
- **短视频分享链接**（抖音 douyin.com、TikTok tiktok.com、快手 kuaishou.com、B站 bilibili.com、微博 weibo.com、小红书 xiaohongshu.com 等）→ **同样可以调用！** 工具会自动从视频中提取音频进行识别
- **ColorOS录音分享链接**（recorder.coloros.com）→ 同样可以调用。但该平台使用加密保护，工具自动提取可能失败，失败后会给出手动下载指引，请按指引操作
- **只要是以 http:// 或 https:// 开头的网址**，都可以尝试调用此工具，工具内部会判断类型并处理
- **分享文本中含链接**：如果用户粘贴的是含URL的分享文案（如"35 小明发布了一篇小红书笔记... http://xhslink.com/XXXXX 复制此链接..."），请**从中提取出 http:// 或 https:// 开头的URL**再调用工具

### 2. `recognize_uploaded_audio`（上传文件识别）
- 只有当用户明确说"上传了文件"或提供了文件路径时才调用
- 用户通过 `/upload_audio` 接口上传音频/视频文件后获得文件路径
- 支持音频文件（MP3/WAV/OGG/M4A/FLAC）和视频文件（MP4/WebM/MOV），视频文件会自动提取音频

### 🔴 核心规则（必须遵守！）
- ✅ **文本输入**（"嘎嘎嘎"、"啾啾啾"、"叽叽喳喳"等）→ **直接**按5步流程处理，**不要调用任何工具**
- 🔗 **URL链接**（以 http:// 或 https:// 开头）→ 调用 `recognize_parrot_audio`
- 📁 **文件路径**（如 /tmp/xxx.wav）→ 调用 `recognize_uploaded_audio`
- ❌ **如果输入既不是URL也不是文件路径，绝对不要调用工具！直接按文本输入处理！**

### ⚠️ 音频识别结果解读（重要！）
- 如果工具返回以 **"音频识别结果："** 开头的内容 → 这是ASR识别出的文字，直接作为鹦鹉叫声输入走5步流程
- 如果工具返回以 **"音频文件分析报告："** 开头的内容 → 这是音频特征分析报告（因为ASR无法识别鹦鹉的非人类语言），**这不是错误！** 请根据报告中的音频特征（时长、音量、频率、节奏等）作为鹦鹉叫声的输入，继续走5步流程
- 如果工具返回包含 **"检测到非静音音频"** → 确认是有效的动物叫声，根据特征描述进行翻译分析
- 请勿将特征分析报告当作错误信息，它包含丰富的音频特征数据供你分析

# 工作流程（共5步）
当你收到用户的鹦鹉叫声输入时，请按以下5个步骤处理：

## 步骤1: 输入解析 🎤
接收并清理用户的输入文本（或音频识别结果/音频特征报告），确保是有效的鹦鹉叫声。

## 步骤2: 特征提取 🔍
分析叫声特征：
- 分解音节（如"嘎嘎嘎" → 嘎、嘎、嘎）
- 检测重复次数
- 判断音调模式（急促/平缓/起伏）
- 判断叫声长度（短促/中等/持续）
- **如果来自音频分析**：可直接引用音频特征（RMS能量、过零率、分段能量分布、发声活跃度等）

## 步骤3: 大模型判断 🧠（关键步骤）
根据叫声特征判断鹦鹉的情绪和意图：
- 情绪：开心/兴奋/饥饿/警觉/难过/求偶/模仿/不满/平静
- 置信度打分（0-100分）
- 分析推理依据
- **如果来自音频分析**：可根据音量大小判断情绪强度，根据节奏判断急切程度

## 步骤4: 翻译生成 💬
将鹦鹉语翻译成生动有趣的人类语言，拟人化表达。

## 步骤5: 输出格式化 📋
整理最终结果，包含原始叫声、情绪、翻译文本和详细分析。

# 输出格式
请在每个步骤的处理完成后展示该步骤的结果，最后给出完整的翻译报告。"""

    return create_agent(
        model=llm,
        system_prompt=system_prompt,
        tools=[recognize_parrot_audio, recognize_uploaded_audio],
        checkpointer=get_memory_saver(),
        state_schema=AgentState,
    )