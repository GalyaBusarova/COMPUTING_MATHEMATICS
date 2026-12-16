# Вычислительная математика · МФТИ

| Работа | Исходники | Результаты |
|---|---|---|
| 1. Дифференцирование | [differentiation](differentiation) | [5 графиков и CSV](differentiation/results) |
| 2. СЛАУ | [linear_systems](linear_systems) | [график и таблицы](linear_systems/results) |
| 3. Нелинейные задачи | [nonlinear](nonlinear) | [8 графиков и таблицы](nonlinear/results) |
| 4. Приближение функций | [approximation](approximation) | [Графики и таблица](approximation/results) |
| 5. Численное интегрирование | [integration](integration) | [Графики и таблицы](integration/results) |

## 1. Численное дифференцирование

[Описание работы и выводы](differentiation/README.md).

![Пример графика](differentiation/results/function_1.png)

## 2. Решение СЛАУ

[Описание алгоритмов и результаты](linear_systems/README.md). II.10.5, вариант **м**. Можно задать собственную систему в JSON.

![Сходимость](linear_systems/results/convergence.png)

## 3. Нелинейные уравнения и системы

[Условия, формулы, отделение корней и выводы](nonlinear/README.md). IV.12.3 (д, м), IV.12.4 (в), IV.12.6 (г).

![Сходимость для IV.12.6](nonlinear/results/12_6_g_convergence.png)

## 4. Приближение функций

[Условие, алгоритмы и выводы](approximation/README.md). VI.9.29 — экстраполяция населения США на 2010 год. Полином Ньютона, естественный кубический сплайн с собственной прогонкой и МНК с QR-разложением.

![Прогноз населения](approximation/results/comparison.svg)

## 5. Численное интегрирование

[Условия, формулы, результаты и выводы](integration/README.md). VII.9.5 (а), VII.9.10 (а), VII.9.12 (а) — методы Ньютона–Котеса, Гаусса и Монте-Карло, интегралы с особенностью и от осциллирующей функции.

![Сходимость квадратур](integration/results/convergence.svg)
