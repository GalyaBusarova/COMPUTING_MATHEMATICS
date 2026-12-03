# Вычислительная математика · МФТИ

Три квалификационные лабораторные работы. Python, NumPy (арифметика массивов) и Matplotlib (графики). Методы реализованы явно, без готовых решателей SciPy. NumPy применяется также для диагностики спектра и числа обусловленности.

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate  # macOS / Linux
pip install -r requirements.txt
python -m differentiation.experiment --show
python -m linear_systems.experiment --show
python -m nonlinear.experiment --show
python -m unittest discover -s tests -v
```

Без флага --show сохраняются изображения и таблицы, но окна не открываются. Запускать команды из корня проекта.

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

## Источники

- Е. Н. Аристова, Н. А. Завьялова, А. И. Лобанов. Практические занятия по вычислительной математике в МФТИ, ч. 1, 2021. II.10.5 (с. 69), IV.12.3–IV.12.6 (с. 106–107).
- С. П. Куксенко, Т. Р. Газизов. Итерационные методы решения СЛАУ с плотной матрицей, 2007.
- В. В. Пузикова. Решение СЛАУ методом BiCGStab с предобусловливанием, 2011.
- И. О. Арушанян. Численные алгоритмы решения нелинейных уравнений, 2018.
- Задание преподавателя и дополнительные материалы курса.
