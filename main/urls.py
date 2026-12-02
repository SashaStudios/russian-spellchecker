from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name = 'home'),
    path('about-us', views.about, name = 'about'),
    path('api/word-count/', views.word_count, name='word_count'),
]
