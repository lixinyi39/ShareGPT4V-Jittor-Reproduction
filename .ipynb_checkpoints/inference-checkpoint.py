import jittor as jt
from model import ShareGPT4V_Projector
from PIL import Image
import numpy as np

def run_demo(image_path):
    # 1. 加载训练好的权重
    model = ShareGPT4V_Projector()
    model.load("checkpoints/projector_final.pkl")
    model.eval()

    # 2. 模拟视觉特征提取 (对齐论文 CLIP-L/14 [cite: 339])
    
    mock_vision_feature = jt.randn((1, 1024))
    
    # 3. 模态转换
    with jt.no_grad():
        aligned_feature = model(mock_vision_feature)
    
    print(f">>> 视觉特征已成功对齐至文本空间，输出维度: {aligned_feature.shape}")
    
if __name__ == "__main__":
    run_demo("data/test_image.jpg")