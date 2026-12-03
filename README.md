# Вычислительная математика · МФТИ

Три квалификационные лабораторные работы. Python, NumPy и Matplotlib. Численные алгоритмы реализованы явно, без готовых решателей SciPy.

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m differentiation.experiment --show
python -m linear_systems.experiment --show
python -m nonlinear.experiment --show
python -m unittest discover -s tests -v
```

Без `--show` сохраняются изображения и таблицы. Запускать из корня проекта.

| Работа | Описание |
|---|---|
| 1. Численное дифференцирование | [differentiation](differentiation/README.md) |
| 2. СЛАУ, II.10.5 (м) | [linear_systems](linear_systems/README.md) |
| 3. Нелинейные задачи, IV.12.3 (д, м), IV.12.4 (в), IV.12.6 (г) | [nonlinear](nonlinear/README.md) |
