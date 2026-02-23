import json
import matplotlib.pyplot as plt

def run_analysis():
    # 加载 23K 核心数据进行量化分析
    with open('data/sft_23k.json', 'r') as f:
        data = json.load(f)

    # 统计描述词字符长度，体现 Better Captions 核心论点
    lengths = [len(item['conversations'][1]['value']) for item in data]
    avg_len = sum(lengths) / len(lengths)

    plt.figure(figsize=(10, 6))
    plt.hist(lengths, bins=50, color='#69b3a2', edgecolor='black', alpha=0.7)
    plt.axvline(avg_len, color='red', linestyle='dashed', linewidth=1, label=f'Avg: {avg_len:.1f}')
    plt.title("ShareGPT4V-23K: Caption Length Distribution")
    plt.xlabel("Character Length")
    plt.ylabel("Sample Count")
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.savefig('data/caption_analysis.png')
    print(f">>> 数据分析完成！平均描述长度: {avg_len:.1f} 字符。图表保存至 data/caption_analysis.png")

if __name__ == "__main__":
    run_analysis()
