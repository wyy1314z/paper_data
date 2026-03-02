import pandas as pd

# 输入输出路径
input_json_path = "introductions.json"
output_json_path = "intro_sampled.json"

# 读取数据
df = pd.read_json(input_json_path, lines=True)
print(f"原始行数: {len(df)}")

# 计算保留比例
sample_frac = 1 / 300

# 随机抽样（保持随机性可重复）
df_sampled = df.sample(frac=sample_frac, random_state=42)
print(f"抽样后行数: {len(df_sampled)}")

# 保存为新文件
df_sampled.to_json(output_json_path, orient='records', lines=True, force_ascii=False)

print(f"\n✅ 抽样完成！已保存到 {output_json_path}")
print(f"最终保留比例: {len(df_sampled) / len(df):.5f}")








