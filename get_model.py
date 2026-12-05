from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

REPO_ID = "Helsinki-NLP/opus-mt-nl-en"
LOCAL_MODEL_DIR = "Helsinki-NLP/opus-mt-nl-en"

tokenizer = AutoTokenizer.from_pretrained(REPO_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(REPO_ID)

tokenizer.save_pretrained(LOCAL_MODEL_DIR)
model.save_pretrained(LOCAL_MODEL_DIR)
