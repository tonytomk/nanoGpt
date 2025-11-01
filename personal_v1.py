from transformers import AutoTokenizer, AutoModelForQuestionAnswering, pipeline
import torch
import os

# Load your personal dataset
with open('personal.txt', 'r', encoding='utf-8') as f:
    context = f.read()

# Use a small, fast model for demo; for production, use 'deepset/roberta-base-squad2' or similar
MODEL_NAME = 'distilbert-base-uncased-distilled-squad'
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)

# Create QA pipeline
qa_pipeline = pipeline('question-answering', model=model, tokenizer=tokenizer)

if __name__ == "__main__":
    print("Personal Q&A Bot (HuggingFace Transformers)")
    print("Type 'exit' to quit.")
    while True:
        question = input("Ask a question about your resume: ")
        if question.lower() == 'exit':
            break
        result = qa_pipeline({'context': context, 'question': question})
        print(f"Answer: {result['answer']}")
