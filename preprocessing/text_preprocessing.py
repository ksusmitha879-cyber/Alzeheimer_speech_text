from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

def tokenize_text(text):
    return tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )

if __name__ == "__main__":
    sample = "The participant describes a picture."

    tokens = tokenize_text(sample)

    print(tokens["input_ids"].shape)
    print(tokens["attention_mask"].shape)