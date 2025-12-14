# ScenGAN Reproduction

Воспроизведение статьи **"ScenGAN: Attention-Intensive Generative Model for Uncertainty-Aware Renewable Scenario Forecasting"** (Y. Wu et al., 2025).

## Описание

ScenGAN — это генеративно-состязательная сеть (GAN) с механизмом внимания для прогнозирования сценариев выработки возобновляемой энергии с учётом неопределённости.

### Ключевые особенности модели:
- **Generator** с Bayesian Deep Learning и Adaptive Instance Normalization (AdaIN)
- **Discriminator** с механизмом Self-Attention
- Обработка метеорологических данных, прогнозов и исторических траекторий
- Квантификация алеаторной и эпистемической неопределённости

## Установка

```bash
# Установка poetry (если не установлен)
curl -sSL https://install.python-poetry.org | python3 -

# Установка зависимостей
poetry install

# Активация виртуального окружения
poetry shell
```

## Загрузка данных

```bash
# Загрузка всех датасетов
make download-all

# Или по отдельности:
make download-gefcom2014
make download-elia
```

## Запуск

```bash
# Запуск Jupyter notebook
make notebook

# Запуск обучения
make train

# Запуск тестов
make test
```

## Структура проекта

```
project_generative_hse/
├── data/                    # Данные
│   ├── raw/                 # Сырые данные
│   └── processed/           # Предобработанные данные
├── notebooks/               # Jupyter notebooks
│   └── scengan_experiment.ipynb
├── src/                     # Исходный код
│   ├── data/               # Модули загрузки данных
│   ├── models/             # Архитектура ScenGAN
│   ├── training/           # Пайплайн обучения
│   ├── metrics/            # Метрики оценки
│   └── utils/              # Вспомогательные функции
├── tests/                   # Тесты
├── Makefile                 # Команды автоматизации
├── pyproject.toml          # Конфигурация Poetry
└── README.md               # Документация
```

## Датасеты

1. **GEFCom2014** — Global Energy Forecasting Competition 2014, Wind Track
   - 10 ветряных зон
   - Почасовые данные за 2012-2013 гг.
   - Метеорологические переменные: U10, U100, V10, V100

2. **Elia** — Belgian TSO Open Data
   - Данные выработки ветряной и солнечной энергии
   - Почасовое разрешение

## Метрики

- **RMSE** — Root Mean Square Error (детерминистическая)
- **CRPS** — Continuous Ranked Probability Score (вероятностная)
- **Pinball Score** — квантильные потери
- **APD** — Average Probability Deviation
- **VKscore** — метрика пространственной корреляции

## Ссылки

- [Оригинальная статья (arXiv)](https://arxiv.org/abs/2509.17119)
- [GEFCom2014](https://www.sciencedirect.com/science/article/pii/S0169207016000133)
- [Elia Open Data](https://www.elia.be/en/grid-data/open-data)
