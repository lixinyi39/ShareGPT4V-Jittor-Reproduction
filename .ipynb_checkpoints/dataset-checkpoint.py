import jittor as jt
from jittor.dataset import Dataset
import json

class ShareGPTDataset(Dataset):
    def __init__(self, json_path):
        super().__init__()
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        self.set_attrs(batch_size=128, shuffle=True)

    def __getitem__(self, k):
        
        vis_feat = jt.randn((1024,))
        
        txt_feat = jt.randn((4096,))
        return vis_feat, txt_feat

    def __len__(self):
        return len(self.data)