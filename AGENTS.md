# ScenGAN Reproduction Project

## Правила оформления документации

**ВАЖНО:** В документации проекта не используются эмодзи и смайлики. Все заголовки, разделы и текст должны быть оформлены строго и профессионально, без декоративных символов.

---

## Обзор проекта

Этот проект представляет собой воспроизведение научной статьи **"ScenGAN: Attention-Intensive Generative Model for Uncertainty-Aware Renewable Scenario Forecasting"** (Y. Wu et al., 2025).

**ScenGAN** — это генеративно-состязательная сеть (GAN) с механизмом внимания, предназначенная для прогнозирования сценариев выработки возобновляемой энергии с учётом неопределённости.

### Ключевые особенности модели:
- **Generator** с Bayesian Deep Learning и Adaptive Instance Normalization (AdaIN)
- **Discriminator** с механизмом Self-Attention
- Обработка метеорологических данных, прогнозов и исторических траекторий
- Квантификация алеаторной и эпистемической неопределённости

### Технический стек:
- Python 3.10+
- PyTorch 2.1.0+ (глубокое обучение)
- NumPy, Pandas, SciPy (обработка данных)
- Scikit-learn (метрики и препроцессинг)
- Matplotlib, Seaborn (визуализация)
- TensorBoard (мониторинг обучения)
- Poetry (управление зависимостями)

---

## Структура проекта

```
project_generative_hse/
├── data/                          # Данные
│   ├── raw/                       # Сырые данные (GEFCom2014, Elia)
│   └── processed/                 # Предобработанные данные
├── notebooks/                     # Jupyter notebooks для экспериментов
│   └── scengan_experiment.ipynb  # Основной notebook
├── src/                          # Исходный код
│   ├── data/                     # Загрузка и обработка данных
│   │   ├── gefcom_loader.py     # Загрузчик GEFCom2014
│   │   ├── elia_loader.py       # Загрузчик Elia
│   │   └── data_processor.py    # Препроцессинг данных
│   ├── models/                   # Архитектура ScenGAN
│   │   ├── generator.py         # Generator с Bayesian DL + AdaIN
│   │   ├── discriminator.py     # Discriminator с Self-Attention
│   │   ├── layers.py            # Кастомные слои (AdaIN, Attention)
│   │   └── scengan.py           # Полная модель ScenGAN
│   ├── training/                 # Пайплайн обучения
│   │   ├── trainer.py           # Класс Trainer для GAN
│   │   └── train_scengan.py     # Скрипт запуска обучения
│   ├── metrics/                  # Метрики оценки
│   │   ├── deterministic.py     # RMSE, MAE, MAPE
│   │   ├── probabilistic.py     # CRPS, Pinball Score, APD
│   │   └── spatial.py           # VKscore (пространственная корреляция)
│   └── utils/                    # Вспомогательные функции
│       ├── config.py            # Конфигурация
│       ├── seed.py              # Воспроизводимость
│       └── visualization.py     # Визуализация результатов
├── tests/                        # Тесты
│   ├── test_data.py             # Тесты загрузки данных
│   ├── test_metrics.py          # Тесты метрик
│   └── test_models.py           # Тесты моделей
├── Makefile                      # Команды автоматизации
├── pyproject.toml               # Конфигурация Poetry
└── README.md                    # Документация
```

---

## Архитектура модели

### Generator
Файл: `src/models/generator.py`

**Компоненты:**
1. **Encoder** — обрабатывает входные данные (метео, прогнозы, траектории)
2. **Bayesian Layers** — квантификация эпистемической неопределённости
3. **AdaIN (Adaptive Instance Normalization)** — условная нормализация
4. **Decoder** — генерация прогнозных сценариев

**Входы:**
- Метеорологические данные (U10, U100, V10, V100)
- Прогнозы NWP (Numerical Weather Prediction)
- Исторические траектории выработки

**Выход:**
- Множество вероятностных сценариев (N_scenarios)

### Discriminator
Файл: `src/models/discriminator.py`

**Компоненты:**
1. **Multi-head Self-Attention** — захват временных зависимостей
2. **Convolutional layers** — извлечение признаков
3. **Classification head** — Real/Fake discrimination

**Особенность:** Использует механизм внимания для фокусировки на критических временных точках.

### ScenGAN (полная модель)
Файл: `src/models/scengan.py`

Объединяет Generator и Discriminator с:
- Adversarial loss (WGAN-GP)
- Reconstruction loss (L1/L2)
- Diversity loss (для разнообразия сценариев)

---

## Датасеты

### 1. GEFCom2014 (Global Energy Forecasting Competition 2014)
- **Источник:** Wind Track GEFCom2014
- **Содержание:** 10 ветряных зон, почасовые данные за 2012-2013 гг.
- **Переменные:** U10, U100, V10, V100 (компоненты ветра)
- **Загрузчик:** `src/data/gefcom_loader.py`

### 2. Elia (Belgian TSO Open Data)
- **Источник:** Elia Grid Data Portal
- **Содержание:** Данные выработки ветряной и солнечной энергии
- **Разрешение:** Почасовое
- **Загрузчик:** `src/data/elia_loader.py`

### Препроцессинг
Файл: `src/data/data_processor.py`

**Шаги:**
1. Загрузка сырых данных
2. Очистка (пропуски, выбросы)
3. Нормализация (StandardScaler)
4. Создание временных окон (sliding windows)
5. Train/Val/Test split

---

## Метрики оценки

### Детерминистические (`src/metrics/deterministic.py`)
- **RMSE** — Root Mean Square Error
- **MAE** — Mean Absolute Error
- **MAPE** — Mean Absolute Percentage Error

### Вероятностные (`src/metrics/probabilistic.py`)
- **CRPS** — Continuous Ranked Probability Score
- **Pinball Score** — Квантильные потери
- **APD** — Average Probability Deviation
- **Reliability Diagram** — калибровка вероятностей

### Пространственные (`src/metrics/spatial.py`)
- **VKscore** — Variogram Score для пространственной корреляции

---

## Быстрый старт

### Установка
```bash
# Установка Poetry (если не установлен)
curl -sSL https://install.python-poetry.org | python3 -

# Установка зависимостей
poetry install

# Активация окружения
poetry shell
```

### Загрузка данных
```bash
# Загрузка всех датасетов
make download-all

# Или по отдельности:
make download-gefcom2014
make download-elia

# Препроцессинг
make prepare-data
```

### Обучение модели
```bash
# Обучение на GEFCom2014
make train-gefcom

# Обучение на Elia
make train-elia

# Кастомное обучение
poetry run python -m src.training.train_scengan --dataset gefcom2014 --epochs 100
```

### Эксперименты в Jupyter
```bash
make notebook
# Откройте notebooks/scengan_experiment.ipynb
```

### Тестирование
```bash
# Запуск всех тестов
make test

# Линтинг
make lint

# Форматирование кода
make format
```

---

## Тестирование

Проект использует pytest для тестирования:

- `tests/test_data.py` — тесты загрузки и обработки данных
- `tests/test_metrics.py` — тесты корректности метрик
- `tests/test_models.py` — тесты архитектуры моделей

**Запуск:**
```bash
pytest tests/ -v
```

---

## Основные концепции и паттерны

### 1. Bayesian Deep Learning
Генератор использует Bayesian слои для квантификации **эпистемической неопределённости** (неопределённость модели).

**Реализация:**
- Variational layers с обучаемыми параметрами μ и σ
- MC Dropout для sampling

### 2. Adaptive Instance Normalization (AdaIN)
Условная нормализация для инжекта условной информации (метео-прогнозы).

**Формула:**
```
AdaIN(x, y) = σ(y) * ((x - μ(x)) / σ(x)) + μ(y)
```

### 3. Self-Attention Mechanism
Discriminator использует multi-head attention для фокусировки на важных временных точках.

**Преимущества:**
- Захват long-range dependencies
- Интерпретируемость (attention weights)

### 4. WGAN-GP (Wasserstein GAN with Gradient Penalty)
Стабилизация обучения GAN через:
- Wasserstein loss вместо JS divergence
- Gradient penalty для Lipschitz constraint

---

## Конфигурация

Параметры моделей и обучения настраиваются через:
- `src/utils/config.py` — конфигурационный класс
- YAML файлы (опционально)
- Аргументы командной строки

**Основные параметры:**
```python
batch_size = 64
learning_rate_G = 0.0001
learning_rate_D = 0.0004
n_scenarios = 50
hidden_dim = 128
n_heads = 8  # для multi-head attention
```

---

## Ссылки и ресурсы

- [Оригинальная статья (arXiv)](https://arxiv.org/abs/2509.17119)
- [GEFCom2014 Dataset](https://www.sciencedirect.com/science/article/pii/S0169207016000133)
- [Elia Open Data Portal](https://www.elia.be/en/grid-data/open-data)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Wasserstein GAN](https://arxiv.org/abs/1701.07875)

---

## Разработка

### Стиль кода
- **Black** для форматирования (line length = 100)
- **isort** для сортировки импортов
- **flake8** для линтинга
- **mypy** для type checking

```bash
# Автоматическое форматирование
make format

# Проверка качества кода
make lint
```

### Воспроизводимость
Проект использует фиксацию random seeds для воспроизводимости:
- `src/utils/seed.py` — функция `set_seed()`

### Мониторинг обучения
- TensorBoard для отслеживания loss и метрик
- Логирование в консоль через tqdm

---

## Известные проблемы и ограничения

1. **GEFCom2014 download** — может требовать ручной загрузки из-за ограничений ScienceDirect
2. **Memory usage** — при большом числе сценариев (N_scenarios > 100) требуется значительная память
3. **Training stability** — GAN требует тщательной настройки learning rates

---

## TODO / Future Work

- [ ] Добавить поддержку дополнительных датасетов
- [ ] Реализовать distributed training (DDP)
- [ ] Добавить pre-trained модели
- [ ] Создать веб-интерфейс для демонстрации
- [ ] Оптимизировать inference (TorchScript/ONNX)

---

## Автор

**Artem Lavrov**

---

## Лицензия

См. LICENSE файл (если есть)

---

## Вклад в проект

При внесении изменений:
1. Создайте feature branch
2. Напишите тесты для новой функциональности
3. Убедитесь, что `make test` и `make lint` проходят успешно
4. Отформатируйте код через `make format`
5. Создайте pull request с описанием изменений

---

**Дата создания документа:** 2025
**Версия:** 1.0
