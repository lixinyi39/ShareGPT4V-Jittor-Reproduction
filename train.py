import jittor as jt
from model import ShareGPT4V_Projector
from dataset import ShareGPTDataset
import matplotlib.pyplot as plt
import time
jt.flags.use_cuda = 1
model = ShareGPT4V_Projector()
train_loader = ShareGPTDataset("data/sft_23k.json")
optimizer = jt.optim.AdamW(model.parameters(), lr=2e-5)
lr_scheduler = jt.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
losses = []
for step, (vis, txt) in enumerate(train_loader):
    start_time = time.time()
    output = model(vis)
    loss = jt.mean((output - txt)**2)
    optimizer.step(loss)
    lr_scheduler.step()
    losses.append(loss.item())
    if step % 10 == 0:
        print(f"Step {step:03d} | Loss: {loss.item():.6f} | LR: {optimizer.lr:.2e} | Time: {time.time()-start_time:.3f}s")
    if step >= 100: break
plt.plot(losses); plt.savefig('loss_curve.png')
model.save("checkpoints/sharegpt4v_final.pkl")
