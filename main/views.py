import os
from django.utils.html import escape
from django.shortcuts import render
from django.http import JsonResponse
from collections import Counter
from .models import CorrectionRequest
from transformers import T5Tokenizer, T5ForConditionalGeneration

# Токенизатор и веса берутся из одного каталога: одинаковый словарь нужен и при кодировании, и при восстановлении текста.
tokenizer = T5Tokenizer.from_pretrained(os.environ.get("SPELL_MODEL", "model"))  # Укажите путь к tokenizer.json и spiece.model
model = T5ForConditionalGeneration.from_pretrained(os.environ.get("SPELL_MODEL", "model"))  # Укажите путь к model.safetensors или pytorch_model.bin


# Обработка главной страницы сайта
def index(request):
    output_text = ''
    input_text = ''  # Переменная для хранения введенного текста
    if request.method == 'POST':
        input_text = request.POST.get('input_text')
        if input_text:
            # Токенизация текста
            inputs = tokenizer(input_text, return_tensors='pt', max_length=512, truncation=True)

            # Генерация исправленного текста
            outputs = model.generate(inputs['input_ids'], max_length=512, num_beams=4, early_stopping=True)
            corrected_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Подсвечиваем ошибки
            output_text = highlight_errors(input_text, corrected_text)

            # Сохраняем в базу данных
            CorrectionRequest.objects.create(
                original_text=input_text,
                corrected_text=corrected_text
            )

    return render(request, 'main/index.html', {'input_text': input_text, 'output_text': output_text})


# Здесь сравнение позиционное. Вставка слова может сместить подсветку следующих слов.
def highlight_errors(original_text, corrected_text):
    original_words = original_text.split()
    corrected_words = corrected_text.split()

    highlighted_text = []

    for orig_word, corr_word in zip(original_words, corrected_words):
        if orig_word != corr_word:
            # Шаблон выводит разметку подсветки. Экранируем текст модели, чтобы символы < и > остались текстом.
            highlighted_text.append(f'<span style="color: red;">{escape(corr_word)}</span>')
        else:
            highlighted_text.append(escape(corr_word))

    # Объединяем слова обратно в строку с подсветкой
    return ' '.join(highlighted_text)


# API для подсчета количества слов
def word_count(request):
    # Получаем все исправленные тексты из базы
    all_corrections = CorrectionRequest.objects.values_list('corrected_text', flat=True)

    # Считаем частоту всех слов
    word_counter = Counter()
    for text in all_corrections:
        words = text.split()  # Разбиваем текст на слова
        word_counter.update(words)

    # Формируем список для ответа
    word_data = [
        {"word": word, "count": count} 
        for word, count in word_counter.items()
    ]

    return JsonResponse({"word_counts": word_data})

# Обработка страницы "О проекте"
def about(request):
    return render(request, 'main/about.html')
