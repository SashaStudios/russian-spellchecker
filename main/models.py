from django.db import models


class CorrectionRequest(models.Model):
    original_text = models.TextField()  # Введённый пользователем текст
    corrected_text = models.TextField()  # Исправленный текст
    timestamp = models.DateTimeField(auto_now_add=True)  # Время запроса

    def __str__(self):
        return f"{self.original_text} -> {self.corrected_text}"


# Create your models here.
