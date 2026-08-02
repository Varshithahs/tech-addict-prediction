import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import torch
from transformers import (
    DistilBertTokenizer, DistilBertForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from datasets import Dataset
import warnings
warnings.filterwarnings('ignore')


print(" Loading Ultimate 15K + 2K Edge Cases Dataset...")

main_df = pd.read_csv('final_15k_14features_dataset.csv')
edge_df = pd.read_csv('final_edge_cases_2k.csv')

full_df = pd.concat([main_df, edge_df], ignore_index=True)
print(f" Total samples: {len(full_df)}")
print("Class distribution:")
print(full_df['label'].value_counts())

# Train/Val/Test Split
train_df, temp_df = train_test_split(
    full_df, test_size=0.2, stratify=full_df['label'], random_state=42
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42
)

print(f" Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")


print("\n Label Encoding...")
label_encoder = LabelEncoder()
label_encoder.fit(full_df['label'])  # Fit on all labels first

# Convert labels to integers BEFORE tokenization
train_df['label_id'] = label_encoder.transform(train_df['label'])
val_df['label_id'] = label_encoder.transform(val_df['label'])
test_df['label_id'] = label_encoder.transform(test_df['label'])

id2label = {i: label for i, label in enumerate(label_encoder.classes_)}
label2id = {label: i for i, label in id2label.items()}
print("  Labels:", id2label)


tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

def tokenize_function(examples):
    """FIXED: Proper tokenization"""
    tokenized = tokenizer(
        examples['text'],
        truncation=True,
        padding=False,  # DataCollator handles padding
        max_length=256,
        return_tensors=None  # Return python lists
    )
    tokenized['labels'] = examples['label_id']  # Add integer labels
    return tokenized

# Convert to HF Datasets with label_id column
train_dataset = Dataset.from_pandas(train_df[['text', 'label_id']])
val_dataset = Dataset.from_pandas(val_df[['text', 'label_id']])
test_dataset = Dataset.from_pandas(test_df[['text', 'label_id']])

# Tokenize
print(" Tokenizing datasets...")
train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=['text', 'label_id'])
val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=['text', 'label_id'])
test_dataset = test_dataset.map(tokenize_function, batched=True, remove_columns=['text', 'label_id'])

# Set format for PyTorch
train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])
val_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])
test_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])


print("\n Loading DistilBERT Model...")
model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',
    num_labels=5,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
print(f" Model on: {device}")


training_args = TrainingArguments(
    output_dir='./final_professional_model',
    num_train_epochs=4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    gradient_accumulation_steps=2,
    warmup_steps=500,
    weight_decay=0.01,
    logging_steps=100,
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='eval_accuracy',
    greater_is_better=True,
    report_to=None,  # No wandb
    save_total_limit=2,
    fp16=torch.cuda.is_available(),
    dataloader_pin_memory=False,  # Fix for Colab
)

# FIXED Data Collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Compute metrics function
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc}


print("\nStarting FIXED Training...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

# Save model
model.save_pretrained('./final_distilbert_professional_model')
tokenizer.save_pretrained('./final_distilbert_professional_model')
import pickle
with open('./final_distilbert_professional_model/label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder.classes_, f)

print(" MODEL SAVED!")


print("\n FINAL TEST RESULTS...")
test_results = trainer.evaluate(test_dataset)
print("Test Results:", test_results)

# Detailed classification report
predictions = trainer.predict(test_dataset)
test_preds = np.argmax(predictions.predictions, axis=1)
test_labels = test_dataset['labels']

print(f"\n FINAL TEST ACCURACY: {accuracy_score(test_labels, test_preds):.3f}")
print("\nCLASSIFICATION REPORT:")
print(classification_report(test_labels, test_preds, target_names=label_encoder.classes_))

with open('production_predictor.py', 'w') as f:
    f.write(predictor_code)