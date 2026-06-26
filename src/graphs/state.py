"""翻译鹦鹉说话 - Graph State 定义"""

from typing import Optional
from pydantic import BaseModel, Field


class ParrotInput(BaseModel):
    """用户输入的鹦鹉叫声"""
    sound: str = Field(description="鹦鹉的叫声文本，如'嘎嘎嘎'、'啾啾啾'等")


class SoundFeature(BaseModel):
    """鹦鹉叫声特征"""
    syllables: list[str] = Field(default_factory=list, description="音节分解")
    repetition_count: int = Field(default=0, description="重复次数")
    tone_pattern: str = Field(default="", description="音调模式（急促/平缓/起伏）")
    length_level: str = Field(default="", description="叫声长度（短促/中等/持续）")


class EmotionJudgment(BaseModel):
    """大模型判断的鹦鹉情绪与意图"""
    emotion: str = Field(default="", description="情绪状态：开心/兴奋/饥饿/警觉/难过/求偶/模仿/不满")
    confidence: float = Field(default=0.0, description="判断置信度")
    intention: str = Field(default="", description="可能的意图描述")
    reasoning: str = Field(default="", description="判断依据说明")


class TranslationResult(BaseModel):
    """翻译结果"""
    translated_text: str = Field(default="", description="翻译后的人类语言")
    style: str = Field(default="", description="翻译风格：直译/意译/拟人")


class OutputResult(BaseModel):
    """最终输出结果"""
    original_sound: str = Field(default="", description="原始叫声")
    emotion: str = Field(default="", description="情绪")
    translation: str = Field(default="", description="翻译结果")
    details: str = Field(default="", description="详细说明（含推理过程）")


class ParrotTranslateState(BaseModel):
    """翻译鹦鹉说话的完整状态"""
    # 输入
    input_text: str = Field(default="", description="用户输入的原始文本")
    
    # 节点1 输出
    parsed_sound: str = Field(default="", description="解析后的鹦鹉叫声")
    
    # 节点2 输出
    features: SoundFeature = Field(default_factory=SoundFeature, description="叫声特征")
    
    # 节点3 输出（大模型判断）
    judgment: EmotionJudgment = Field(default_factory=EmotionJudgment, description="情绪判断")
    
    # 节点4 输出
    translation: TranslationResult = Field(default_factory=TranslationResult, description="翻译结果")
    
    # 节点5 输出
    output: OutputResult = Field(default_factory=OutputResult, description="最终输出")
    
    # 错误信息
    error: Optional[str] = Field(default=None, description="错误信息")