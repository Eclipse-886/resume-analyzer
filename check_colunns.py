from datasets import load_dataset

ds = load_dataset("cnamuangtoun/resume-job-description-fit", split="train")
print("列名:", ds.column_names)
print("第一行数据:", ds[0])