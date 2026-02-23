import jittor as jt
from jittor import nn

class ShareGPT4V_FullArch(nn.Module):
    def __init__(self, vision_hidden=1024, llm_hidden=4096):
        super(ShareGPT4V_FullArch, self).__init__()
        # 1. Projector: 两层 MLP 结构 [cite: 340]
        self.projector = nn.Sequential(
            nn.Linear(vision_hidden, llm_hidden),
            nn.GELU(),
            nn.Linear(llm_hidden, llm_hidden)
        )
        
        # 2. 逻辑组件说明（在汇报中演示）
        # 论文建议：在预训练中开启 Vision Encoder 后半部分的梯度 
        # 在 SFT 阶段：冻结 Vision Encoder，训练 Projector 和 LLM [cite: 357]
        self.vision_encoder_trainable = False 
        self.llm_trainable = True

    def execute(self, vision_features):
        # 视觉嵌入对齐至文本空间 [cite: 349]
        return self.projector(vision_features)