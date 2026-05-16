from datasets import load_dataset
import pandas as pd
import requests
import re
from tqdm import tqdm

# 配置
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3" 

def call_ollama(prompt):
    try:
        response = requests.post(OLLAMA_URL, json={"model": MODEL_NAME, "prompt": prompt, "stream": False}, timeout=60)
        return response.json()['response'].replace('*', '')
    except Exception as e:
        print("Ollama error:", e)
        return None

def extract_score(reply):
    if not reply:
        return 0
    nums = re.findall(r'\d+', reply)
    return int(nums[0]) if nums else 0

# 加载数据集
print("正在加载数据集...")
ds = load_dataset("cnamuangtoun/resume-job-description-fit", split="train")
df = ds.to_pandas()

print(f"数据集大小: {len(df)}")
print("列名:", df.columns.tolist())

# 使用正确的列名
resume_texts = df['resume_text'].tolist()
job_descriptions = df['job_description_text'].tolist()
labels = df['label'].tolist()   # 可选，用于对比

# 取前 5 个简历和前 3 个不同的职位描述（减少测试时间）
sample_resumes = resume_texts[:5]
unique_jobs = list(set(job_descriptions[:10]))[:3]   # 取前3个不同的职位

print(f"测试 {len(sample_resumes)} 份简历，{len(unique_jobs)} 个职位描述")

# 存储结果
all_scores = []

for job in tqdm(unique_jobs, desc="处理职位"):
    scores = []
    for text in sample_resumes:
        prompt = f"""Please assess the match between the following resume and job description.
Resume: {text[:2000]}
Job: {job}
Provide only a matching percentage (0-100). Output exactly: Score: XX
"""
        reply = call_ollama(prompt)
        score = extract_score(reply)
        scores.append(score)
    all_scores.append(scores)

# 转换为 DataFrame（行=简历，列=职位）
scores_df = pd.DataFrame(all_scores).T
scores_df.columns = [f"Job_{i+1}" for i in range(len(unique_jobs))]
scores_df['best_score'] = scores_df.max(axis=1)

print("\n=== 测试结果 ===")
print(f"平均最佳匹配分: {scores_df['best_score'].mean():.2f}")
print(f"最低分: {scores_df['best_score'].min()}, 最高分: {scores_df['best_score'].max()}")
print("\n分数分布:")
print(scores_df['best_score'].value_counts().sort_index())

# 保存结果
scores_df.to_csv("huggingface_test_result.csv", index=False)
print("\n详细结果已保存到 huggingface_test_result.csv")