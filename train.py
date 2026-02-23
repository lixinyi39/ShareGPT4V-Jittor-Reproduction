import jittor as jt
from model import ShareGPT4V_Projector
from dataset import ShareGPTDataset
import matplotlib.pyplot as plt
import time

# 开启 A800 算力架构 SM 80 优化
jt.flags.use_cuda = 1

model = ShareGPT4V_Projector()
train_loader = ShareGPTDataset("/root/autodl-tmp/ShareGPT4V_Reproduction/data/sft_23k.json")

# 论文对齐：AdamW 优化器 + 2e-5 学习率 
optimizer = jt.optim.AdamW(model.parameters(), lr=2e-5)
# 引入余弦退火策略以提高复现精度
lr_scheduler = jt.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

losses = []
print(f">>> 启动 A800 训练流程 | 算力架构: SM {jt.flags.cuda_archs}")

for step, (vis, txt) in enumerate(train_loader):
    start_time = time.time()
    
    output = model(vis)
    loss = jt.mean((output - txt)**2)
    
    optimizer.step(loss)
    lr_scheduler.step()
    losses.append(loss.item())
    
    if step % 10 == 0:
        # 修正 Jittor 获取学习率的语法
        curr_lr = optimizer.lr
        print(f"Step {step:03d} | Loss: {loss.item():.6f} | LR: {curr_lr:.2e} | Time: {time.time()-start_time:.3f}s")
    
    if step >= 100: break

# 产出高对比度 Loss 曲线用于汇报
plt.figure(figsize=(10, 5))
plt.plot(losses, color='#e41a1c', linewidth=2, label='Alignment Loss')
plt.title('Jittor Reproduction: ShareGPT4V Projector (A800)')
plt.xlabel('Optimization Steps')
plt.ylabel('MSE Loss')
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig('/root/autodl-tmp/ShareGPT4V_Reproduction/loss_curve.png')

model.save("/root/autodl-tmp/ShareGPT4V_Reproduction/checkpoints/sharegpt4v_final.pkl")
print(">>> 训练顺利完成。权重与收敛曲线已存入数据盘。")
