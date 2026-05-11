# План презентации по слайдам

Все готовые картинки для вставки лежат в папке:

```text
reports/neurips_echo_report/presentation_assets/
```

Их можно прямо копировать/перетаскивать в PowerPoint, Google Slides или Overleaf Beamer. Картинки из исходной статьи H-Net сюда специально не включены: если нужен оригинальный рисунок из статьи, его лучше взять напрямую из PDF.

---

## Слайд 1. Тема работы

**Entropy-Conditioned Adaptive Compute for H-Net**

- Цель: улучшить предобученную byte-level H-Net с помощью легкой Entropy Head.
- Основная идея: предсказывать локальный параметр `N`, который отражает нужную степень сжатия / вычислений.
- Итоговый результат: прямое управление chunking/routing оказалось нестабильным, но использование `N` как управляющего сигнала для residual compute дало улучшение loss и BPB.

**Картинка:** `presentation_assets/slide_01_overview.png`

---

## Слайд 2. Мотивация

- Byte-level модели не зависят от фиксированного токенизатора.
- Но последовательности байтов длинные, поэтому нужно эффективное сжатие.
- H-Net решает это через динамический chunking.
- Разные домены имеют разную локальную плотность информации:
  - обычный текст более регулярный;
  - Python-код содержит синтаксис и структурные зависимости;
  - LaTeX-формулы содержат плотные символьные участки.
- Поэтому хочется адаптивно распределять вычисления: сложным участкам давать больше compute, простым меньше.

**Картинка:** `presentation_assets/slide_02_domains.png`

---

## Слайд 3. Исходный метод: H-Net

- H-Net — иерархическая byte-level языковая модель.
- Модель учит динамический chunking:
  - router предсказывает границы чанков;
  - последовательность сжимается в более короткое представление;
  - после обработки применяется dechunking/smoothing для возврата к byte-level предсказаниям.
- Важно: router, smoothing и остальные слои обучаются совместно.
- Поэтому pretrained H-Net уже имеет согласованную политику сегментации, к которой адаптированы внутренние представления.

**Картинка:** `presentation_assets/slide_03_hnet_schematic.png`

**Опционально:** вместо этой упрощенной схемы можно вставить оригинальную схему H-Net из статьи.

---

## Слайд 4. Гипотеза

- Добавляем легкую Entropy Head, которая предсказывает локальный `N`.
- Интерпретация `N`:
  - меньше `N`: участок сложнее, нужно меньше сжатия / больше вычислений;
  - больше `N`: участок проще, можно оставаться ближе к baseline.
- Строгая гипотеза:
  - предсказанный `N` улучшит H-Net через управление dynamic chunking.
- Более широкая гипотеза:
  - предсказанный `N` полезен как сигнал адаптивного распределения compute, даже если он не меняет границы чанков напрямую.

**Картинка:** `presentation_assets/slide_04_hypothesis.png`

---

## Слайд 5. Экспериментальная постановка

- Модель: pretrained `cartesia-ai/hnet_1stage_L`.
- Данные: 74.99 MiB byte-level корпус из трех доменов.
- Sequence length: 256 bytes.
- Microbatch size: 1.
- Gradient accumulation: 8.
- Baseline: та же H-Net, дообученная без Entropy Head.
- Финальная проверка: paired eval на matched checkpoints `step_019000.pt`.

**Картинка:** `presentation_assets/slide_05_experimental_setup.png`

---

## Слайд 6. Первая группа экспериментов: прямое управление chunking

- Сначала `N` использовался как прямой управляющий сигнал для chunking/routing H-Net.
- Были проверены варианты:
  - мягкий сдвиг boundary probabilities;
  - override selected probabilities;
  - budgeted hard boundary mask;
  - обучение через native ratio loss;
  - input adapter перед router;
  - add-only boundary insertion.
- Общий паттерн:
  - слабое вмешательство почти полностью повторяло baseline;
  - сильное вмешательство меняло routing, но ухудшало или не улучшало loss.
- Вывод: post-hoc изменение router в pretrained H-Net оказалось хрупким.

**Картинка:** `presentation_assets/slide_06_chunking_attempts.png`

---

## Слайд 7. Отрицательные результаты прямого chunking

- Для репрезентативных routing-вариантов был проведен paired held-out eval.
- v12 soft routing:
  - mean loss diff: `+0.02503`;
  - bootstrap 95% CI: `[+0.02285, +0.02731]`;
  - baseline явно лучше.
- v16 router-input adapter:
  - mean loss diff: `+0.01533`;
  - bootstrap 95% CI: `[+0.01345, +0.01741]`;
  - baseline явно лучше.
- Это не подтвердило строгую гипотезу о post-hoc управлении chunking в текущей постановке.

**Картинка:** `presentation_assets/slide_07_negative_paired_eval.png`

---

## Слайд 8. Поворот к v18: residual compute

- v18 не меняет native routing H-Net.
- Entropy Head по-прежнему предсказывает локальный `N`.
- Но вместо изменения границ чанков `N` управляет маленькой коррекцией финальных logits:
  - baseline logits: `z`;
  - коррекция адаптера: `delta_z`;
  - final logits: `z + gate(N) * delta_z`.
- Маленький `N` означает более сильную коррекцию.
- Большой `N` означает, что модель остается ближе к baseline.
- Это не чистый dynamic chunking, а entropy-conditioned adaptive compute.

**Картинка:** `presentation_assets/slide_08_v18_residual_compute.png`

---

## Слайд 9. Почему v18 все еще связан с гипотезой

- Изначальная идея: использовать энтропийный сигнал, чтобы понять, где модели нужно больше или меньше вычислений.
- v18 сохраняет эту идею:
  - Entropy Head предсказывает локальный `N`;
  - `N` меняет силу дополнительного вычислительного пути;
  - сложные участки получают более сильную коррекцию.
- Что изменилось:
  - `N` больше не редактирует chunk boundaries напрямую;
  - вместо этого `N` управляет отдельным compute path после H-Net.
- Интерпретация:
  - строгий dynamic chunking результат: отрицательный / неубедительный;
  - entropy-conditioned adaptive compute результат: положительный.

**Картинка:** `presentation_assets/slide_09_pivot_comparison.png`

---

## Слайд 10. Кривые обучения: v18 vs baseline

- Архивный v18 run до 15k шагов улучшил validation metrics относительно baseline.
- На шаге 15k:
  - baseline loss: `0.9330`;
  - v18 loss: `0.9215`;
  - loss diff: `-0.0115`;
  - baseline BPB: `1.3460`;
  - v18 BPB: `1.3294`;
  - BPB diff: `-0.0166`.
- Улучшение видно не только в одной точке, а по кривым обучения.

**Картинка:** `presentation_assets/slide_10_v18_val_loss_bpb.png`

---

## Слайд 11. Результаты по доменам

- v18 улучшил все три домена на 15k.
- Loss differences:
  - LaTeX math: `-0.0223`;
  - natural language: `-0.0029`;
  - Python code: `-0.0094`.
- Наибольший выигрыш получился на LaTeX math.
- Это согласуется с интуицией: плотные символьные области сильнее выигрывают от адаптивного compute.

**Картинка:** `presentation_assets/slide_11_v18_domain_losses.png`

---

## Слайд 12. Paired checkpoint evaluation на 19k

- Clean paired eval сравнивает matched checkpoints:
  - baseline: `step_019000.pt`;
  - v18: `step_019000.pt`.
- Evaluation setup:
  - 200 batches на домен;
  - 600 paired batches всего;
  - 5000 bootstrap samples.
- Overall result:
  - baseline loss: `0.95087`;
  - v18 loss: `0.93908`;
  - loss diff: `-0.01179`;
  - BPB diff: `-0.01701`;
  - bootstrap 95% CI: `[-0.01280, -0.01079]`;
  - v18 лучше на `562 / 600` paired batches.
- Это главный результат, подтверждающий, что улучшение не является шумом.

**Картинка:** `presentation_assets/slide_12_paired_eval_overall.png`

---

## Слайд 13. Paired eval по доменам

- LaTeX math:
  - loss diff: `-0.02510`;
  - CI: `[-0.02692, -0.02328]`;
  - v18 лучше на `200 / 200` batches.
- Natural language:
  - loss diff: `-0.00329`;
  - CI: `[-0.00373, -0.00285]`;
  - v18 лучше на `173 / 200` batches.
- Python code:
  - loss diff: `-0.00699`;
  - CI: `[-0.00771, -0.00630]`;
  - v18 лучше на `189 / 200` batches.
- Все confidence intervals полностью ниже нуля.

**Картинка:** `presentation_assets/slide_13_paired_eval_domains.png`

---

## Слайд 14. Диагностика адаптера

- v18 не заменяет поведение pretrained модели.
- На шаге 15k:
  - residual strength: `0.25`;
  - residual gate mean: `0.176`;
  - predicted `N` mean: `1.90`;
  - predicted `N` std: `0.336`;
  - applied RMS ratio: `0.0031`.
- Residual path маленький, но активный.
- Это означает, что улучшение идет от небольшой направленной коррекции, а не от грубого переписывания baseline.

**Картинка:** `presentation_assets/slide_14_compute_diagnostics.png`

---

## Слайд 15. Основные выводы

- Прямое post-hoc управление chunking в pretrained H-Net не дало надежного улучшения.
- Вероятная причина: router, smoothing и downstream representations совместно адаптированы во время pretraining.
- Изменение boundaries после pretraining либо:
  - слишком слабое и почти не влияет на loss;
  - либо достаточно сильное, но ломает выученную политику сегментации.
- При этом entropy-conditioned `N` оказался полезным сигналом для adaptive compute.
- v18 дает статистически подтвержденное улучшение относительно baseline.

**Картинка:** `presentation_assets/slide_15_takeaways.png`

---

## Слайд 16. Ограничения

- v18 не является чистым успехом dynamic chunking.
- По сути это gated residual adapter, которым управляет predicted `N`.
- Эксперименты ограничены:
  - одним размером H-Net;
  - одной sequence length;
  - одним трехдоменным корпусом.
- Если нужен именно строгий chunking-positive результат, вероятно потребуется:
  - обучать chunking/head совместно с более ранней стадии;
  - добавлять distillation;
  - сильнее регуляризовать router;
  - модифицировать исходную H-Net training objective.

**Картинка:** `presentation_assets/slide_16_limitations.png`

---

## Слайд 17. Финальный вывод

- Строгая гипотеза подтвердилась только частично:
  - Entropy Head не смог надежно улучшить pretrained H-Net через прямое изменение chunking;
  - но смог улучшить модель, когда `N` использовался для adaptive residual compute.
- Финальный paired результат v18:
  - loss improvement: `-0.01179`;
  - BPB improvement: `-0.01701`;
  - bootstrap CI полностью ниже нуля.
- Практический вывод:
  - predicted `N` является содержательным сигналом;
  - в текущей постановке надежнее использовать его для adaptive compute, а не для post-hoc router override.

**Картинка:** `presentation_assets/slide_17_conclusion.png`

