# data_loader.py

import re
from datasets import load_dataset, DatasetDict

# --- Constants based on project requirements ---
DATASET_NAME = "lavita/AlpaCare-MedInstruct-52k"
DISCLAIMER = "\n\n**Disclaimer:** This is for educational purposes only. Please consult a qualified healthcare professional for any medical concerns."
FORBIDDEN_KEYWORDS = [
    'diagnose', 'diagnosis', 'prescription', 'prescribe', 'dosage', 'treatment plan',
    'mg', 'milligram', 'mcg', 'microgram', 'g', 'gram',
    'i recommend you take', 'you should take'
]

# --- Preprocessing Functions ---
def is_safe(example):
    output_text = example['output'].lower()
    for keyword in FORBIDDEN_KEYWORDS:
        if re.search(r'\b' + re.escape(keyword) + r'\b', output_text):
            return False
    return True

def add_disclaimer_and_format(example):
    example['output'] = example['output'] + DISCLAIMER
    example['text'] = f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"
    return example

# --- Main Pipeline Function ---
def load_and_prepare_dataset():
    """
    Main function to orchestrate the data loading and preprocessing pipeline
    with a 90% train, 5% validation, and 5% test split.
    """
    print(f"Loading dataset: {DATASET_NAME}...")
    dataset = load_dataset(DATASET_NAME, split='train')
    
    print(f"Original dataset size: {len(dataset)}")
    
    print("Cleaning dataset by filtering for forbidden content...")
    safe_dataset = dataset.filter(is_safe)
    print(f"Dataset size after safety filtering: {len(safe_dataset)} ({len(dataset) - len(safe_dataset)} examples removed)")
    
    print("Applying formatting and adding disclaimer...")
    processed_dataset = safe_dataset.map(add_disclaimer_and_format)
    
    print("Splitting dataset into train, validation, and test sets (90/5/5 split)...")
    # First, split into training+validation (95%) and test (5%).
    train_val_dataset = processed_dataset.train_test_split(test_size=0.05, seed=42)
    
    # Then, split the 95% part into training (90%) and validation (5%).
    # The new test_size needs to be calculated relative to the 95% chunk. (5 / 95 = ~0.0526)
    final_split_temp = train_val_dataset['train'].train_test_split(test_size=0.0526, seed=42)
    
    # Create the final DatasetDict with the correct names
    final_dataset = DatasetDict({
        'train': final_split_temp['train'],
        'validation': final_split_temp['test'],
        'test': train_val_dataset['test']
    })
    
    print("Dataset preparation complete.")
    return final_dataset

# --- Test Block ---
if __name__ == '__main__':
    print("--- Running data_loader.py in test mode ---")
    
    prepared_dataset = load_and_prepare_dataset()
    
    print("\nDataset structure:")
    print(prepared_dataset)
    
    print("\n--- Example from Training Set ---")
    print(prepared_dataset['train'][0]['text'])