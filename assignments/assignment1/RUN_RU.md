# Запуск Assignment 1

## Подготовка
- При первом запуске набор данных `SPEECHCOMMANDS` будет скачан автоматически в `assignments/assignment1/data/`.
- Все команды ниже запускаются из корня репозитория.

## Структура
- `assignments/assignment1/main.py` - основная точка входа.
- `assignments/assignment1/service/experiments.py` - обучение, эксперименты и сохранение графиков/результатов.
- `assignments/assignment1/melbanks.py` - реализация слоя `LogMelFilterBanks` в исходном файле задания.

## Основные команды
- Обучение и генерация графиков:
```bash
python assignments/assignment1/main.py
```

- Если данных еще нет локально, первый запуск займет больше времени из-за скачивания и распаковки архива.

## Быстрая проверка
- Проверка импортов и синтаксиса:
```bash
python -m compileall -q assignments/assignment1
```

## Что появится после запуска
- Графики: `assignments/assignment1/plots/`
- Результаты: `assignments/assignment1/plots/results.json`
