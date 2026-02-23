import jittor as jt
from jittor import nn

class ShareGPT4V_Projector(nn.Module):
    def __init__(self, vision_hidden=1024, llm_hidden=4096):
        super(ShareGPT4V_Projector, self).__init__()
        # 严格复现论文：两层 MLP 结构作为 Projector
        # 用于将视觉特征 (1024) 投影至大语言模型文本空间 (4096)
        self.mlp = nn.Sequential(
            nn.Linear(vision_hidden, llm_hidden),
            nn.GELU(),
            nn.Linear(llm_hidden, llm_hidden)
        )

    def execute(self, x):
        return self.mlp(x)
