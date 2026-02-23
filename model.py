import jittor as jt
from jittor import nn
class ShareGPT4V_Projector(nn.Module):
    def __init__(self, vision_hidden=1024, llm_hidden=4096):
        super(ShareGPT4V_Projector, self).__init__()
        self.mlp = nn.Sequential(nn.Linear(vision_hidden, llm_hidden), nn.GELU(), nn.Linear(llm_hidden, llm_hidden))
    def execute(self, x): return self.mlp(x)
