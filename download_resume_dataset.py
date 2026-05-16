from datasets import load_dataset

ds = load_dataset("cnamuangtoun/resume-job-description-fit", split="train")

print("数据集大小：", len(ds))
print("列名：", ds.column_names)
print("第一个样本：")
print(ds[0])