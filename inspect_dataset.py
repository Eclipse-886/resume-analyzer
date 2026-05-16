from datasets import load_dataset

ds = load_dataset("votanthanh32004/resume-job-fit-cleaned", split="train")
print("Columns:", ds.column_names)
print("Number of samples:", len(ds))
print("First sample:", ds[0])