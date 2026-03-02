import pandas as pd
import json

# ==== 输入文件 ====
xlsx1 = "merged_sampled_cs_nc.xlsx"
xlsx2 = "result_no_cs_nc.xlsx"

# ==== 输出文件 ====
output_json = "csv_merged.json"

# ==== 读取 XLSX ====
df1 = pd.read_excel(xlsx1)
df2 = pd.read_excel(xlsx2)

# ==== 合并 ====
merged_df = pd.concat([df1, df2], ignore_index=True)

# ==== 写为非列表 JSON（JSONL 格式）====
with open(output_json, "w", encoding="utf-8") as f:
    for _, row in merged_df.iterrows():
        obj = row.to_dict()
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

print("完成：已输出为非列表 JSON（JSONL 格式）:", output_json)
