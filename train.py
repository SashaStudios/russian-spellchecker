import os
import torch
from transformers import AutoModelForSeq2SeqLM, T5TokenizerFast, Trainer, TrainingArguments
from datasets import load_dataset, Dataset
import pandas as pd
import random
import re

# Параметры
MODEL_NAME = os.environ["BASE_MODEL"]  # Исходная модель
DATASET_NAME = 'ai-forever/spellcheck_punctuation_benchmark'
MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 3e-5

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Используемое устройство:", device)
torch.cuda.empty_cache()
print('Кэш очищен')

# Загрузка токенизатора и модели
tokenizer = T5TokenizerFast.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# Загрузка исходного датасета
dataset = load_dataset(DATASET_NAME, 'MultidomainGold')

def remove_punctuation(text):
    return re.sub(r'[.,]', '', text)

# Увеличение датасета
def generate_mistakes(word, n=5):
    """Создаёт n вариантов с ошибками для одного слова."""
    def drop_random_char(w):  # Удаляет случайный символ
        if len(w) > 1:
            idx = random.randint(0, len(w) - 1)
            return w[:idx] + w[idx+1:]
        return w

    def add_random_char(w):  # Добавляет случайный символ
        idx = random.randint(0, len(w))
        char = random.choice("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
        return w[:idx] + char + w[idx:]

    def swap_adjacent_chars(w):  # Меняет соседние символы
        if len(w) > 1:
            idx = random.randint(0, len(w) - 2)
            return w[:idx] + w[idx+1] + w[idx] + w[idx+2:]
        return w

    def duplicate_random_char(w):  # Дублирует случайный символ
        if len(w) > 0:
            idx = random.randint(0, len(w) - 1)
            return w[:idx] + w[idx] + w[idx] + w[idx+1:]
        return w

    mistakes = []
    for _ in range(n):
        error_type = random.choice([drop_random_char, add_random_char, swap_adjacent_chars, duplicate_random_char])
        mistakes.append(error_type(word))
    return mistakes

# Преобразование исходного датасета в формат DataFrame
original_data = [{"source": item['source'], "correction": item['correction']} for item in dataset['train']]
df = pd.DataFrame(original_data)

# Генерация новых данных с ошибками
augmented_data = []
for _, row in df.iterrows():
    correct_text = row['correction']
    mistakes = generate_mistakes(correct_text)
    for mistake in mistakes:
        augmented_data.append({"source": mistake, "correction": correct_text})

# Объединение исходных и увеличенных данных
df_augmented = pd.DataFrame(augmented_data)
df_combined = pd.concat([df, df_augmented])

# Преобразование в Dataset
augmented_dataset = Dataset.from_pandas(df_combined)

# Токенизация данных
def preprocess_data(batch):
    inputs = [f"Spell correct: {text}" for text in batch['source']]
    targets = batch['correction']
    model_inputs = tokenizer(inputs, max_length=MAX_INPUT_LENGTH, truncation=True, padding="max_length")
    labels = tokenizer(targets, max_length=MAX_TARGET_LENGTH, truncation=True, padding="max_length")
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

tokenized_dataset = augmented_dataset.map(preprocess_data, batched=True)
train_test_split = tokenized_dataset.train_test_split(test_size=0.2)
train_dataset = train_test_split['train']
eval_dataset = train_test_split['test']

# Параметры обучения
training_args = TrainingArguments(
    output_dir="model",
    evaluation_strategy="epoch",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    save_total_limit=1,
    save_strategy="epoch",
    logging_dir='logs',
    logging_steps=500,
    load_best_model_at_end=True,
    metric_for_best_model="loss"
)

# Создание и запуск тренера
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer
)

trainer.train()

# Сохранение модели
trainer.save_model("model")
tokenizer.save_pretrained("model")

print("Обучение завершено и модель сохранена.")
