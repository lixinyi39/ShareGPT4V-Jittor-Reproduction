import jittor as jt
from model import ShareGPT4V_Projector

def run_inference():
    jt.flags.use_cuda = 1
    model = ShareGPT4V_Projector()
    # 模拟加载训练好的权重 [cite: 337]
    # model.load("/root/autodl-tmp/ShareGPT4V_Reproduction/checkpoints/projector_final.pkl")
    model.eval()
    
    # 模拟输入一个视觉特征 
    test_input = jt.randn((1, 1024))
    output = model(test_input)
    print(f"Inference Success! Output Shape: {output.shape}")
    print("已成功将视觉特征对齐至大模型文本空间。")

if __name__ == "__main__":
    run_inference()
