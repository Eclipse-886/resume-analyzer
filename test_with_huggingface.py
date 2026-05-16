import requests
import json
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
import time
import re

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3"
JOB_DESCRIPTIONS = [
    "Looking for a Python developer with experience in Flask and data analysis.",
    "Need a Java developer familiar with Spring Boot and microservices.",
    "Hiring a data scientist with SQL, machine learning, and NLP skills.",
    "Seeking a front-end developer with React and JavaScript expertise."
]

def call_ollama(prompt, max_retries=2):
    payload = {"model": MODEL_NAME, "prompt": prompt, "stream": False}
    for attempt in range(max_retries):
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=60)
            response.raise_for_status()
            raw = response.json()['response']
            return raw.replace('*', '')
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            time.sleep(2)
    return None

def extract_score_from_reply(reply):
    if not reply:
        return 0
    nums = re.findall(r'\d+', reply)
    return int(nums[0]) if nums else 0

def test_resume_batch(resume_texts, job_desc):
    scores = []
    for text in tqdm(resume_texts, desc=f"Testing job: {job_desc[:30]}..."):
        prompt = f"""Please assess the degree of match between the following resume and the job description.
Resume Content:
{text[:3000]}

Job Description:
{job_desc}

Provide only a matching percentage (0-100). Output exactly: Score: XX
"""
        reply = call_ollama(prompt)
        scores.append(extract_score_from_reply(reply))
    return scores

def main():
    print("Loading dataset from HuggingFace: PrakharSrivastava/resume-dataset ...")
    try:
        dataset = load_dataset("PrakharSrivastava/resume-dataset", split="train")
    except Exception as e:
        print(f"Failed to load: {e}")
        print("Trying alternative: Shengliu/Resume-Dataset ...")
        dataset = load_dataset("Shengliu/Resume-Dataset", split="train")
    
    df = dataset.to_pandas()
    print(f"Dataset loaded. Columns: {df.columns.tolist()}")

    text_col = None
    for col in ['resume', 'text', 'Resume', 'content', 'resume_text']:
        if col in df.columns:
            text_col = col
            break
    if text_col is None:
        print("No text column found. Available columns:", df.columns.tolist())
        return
 
    sample_size = 20
    resume_texts = df[text_col].astype(str).head(sample_size).tolist()
    print(f"Testing {len(resume_texts)} resumes against {len(JOB_DESCRIPTIONS)} jobs...")
    
    all_scores = []
    for job in JOB_DESCRIPTIONS:
        scores = test_resume_batch(resume_texts, job)
        all_scores.append(scores)
    
    scores_df = pd.DataFrame(all_scores).T
    scores_df.columns = [f"Job_{i+1}" for i in range(len(JOB_DESCRIPTIONS))]
    best_scores = scores_df.max(axis=1)
    
    print("\n" + "="*50)
    print("TEST RESULTS")
    print("="*50)
    print(f"Number of resumes tested: {len(resume_texts)}")
    print(f"Average best match score: {best_scores.mean():.2f}")
    print(f"Median best match score: {best_scores.median():.2f}")
    print(f"Min: {best_scores.min()}, Max: {best_scores.max()}")
    print("\nScore distribution:")
    bins = [0,10,20,30,40,50,60,70,80,90,100]
    labels = ['0-10','10-20','20-30','30-40','40-50','50-60','60-70','70-80','80-90','90-100']
    cut = pd.cut(best_scores, bins=bins, labels=labels, right=False)
    print(cut.value_counts().sort_index())
    
    scores_df['best_score'] = best_scores
    scores_df.to_csv("huggingface_test_results.csv", index=False)
    print("\nResults saved to huggingface_test_results.csv")

if __name__ == "__main__":
    main()