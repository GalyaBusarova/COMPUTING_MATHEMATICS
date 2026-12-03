# Вычислительная математика · МФТИ

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate  # macOS 
pip install -r requirements.txt
python -m differentiation.experiment --show
python -m linear_systems.experiment --show
python -m nonlinear.experiment --show
python -m unittest discover -s tests -v
```

| Работа | Исходники | Результаты |
|---|---|---|
| 1. Дифференцирование | [differentiation](differentiation) | [5 графиков и CSV](differentiation/results) |
| 2. СЛАУ | [linear_systems](linear_systems) | [график и таблицы](linear_systems/results) |
| 3. Нелинейные задачи | [nonlinear](nonlinear) | [8 графиков и таблицы](nonlinear/results) |

## 1. Численное дифференцирование

[Описание работы и выводы](differentiation/README.md).

![Пример графика](differentiation/results/function_1.png)

## 2. Решение СЛАУ

[Описание алгоритмов и результаты](linear_systems/README.md). II.10.5, вариант **м**. Можно задать собственную систему в JSON.

![Сходимость](linear_systems/results/convergence.png)

## 3. Нелинейные уравнения и системы

[Условия, формулы, отделение корней и выводы](nonlinear/README.md). IV.12.3 (д, м), IV.12.4 (в), IV.12.6 (г).

![Сходимость для IV.12.6](nonlinear/results/12_6_g_convergence.png)


