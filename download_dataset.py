
from datasets import load_dataset

dataset = load_dataset("knkarthick/samsum")

print(dataset)

dataset.save_to_disk("artifacts/samsum_dataset")

print("Dataset downloaded successfully!")