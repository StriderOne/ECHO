# ECHO
Entropy-driven Compression in Hierarchical Operations. An experimental framework for domain-aware dynamic N-ratio scaling in hierarchical LMs using Entropy Head and Mamba-2.


Описание гипотезы: Проверить, повысится ли эффективность иерархических языковых моделей при замене фиксированного коэффициента сжатия N на динамический, вычисляемый «на лету» на основе локальной энтропии скрытых представлений. Предполагается, что модель сможет автономно определять оптимальную степень сжатия в зависимости от домена входных данных.

Мотивация: Использование фиксированного N для всех типов данных приводит к потере информации в плотных текстах (естественный язык, сложные формулы) и избыточным вычислениям в разреженных последовательностях (программный код с жестким синтаксисом). Динамическое сжатие позволит оптимизировать баланс между вычислительными затратами и точностью предсказания, адаптируясь под реальную информационную плотность текущего контекста.

План экспериментов: 
1) Формирование контрастного мини-датасета (50–100 МБ) из трех доменов с разной энтропией: естественный язык (TinyStories), программный код (Python) и высокоэнтропийные данные (математические выражения).
2) Проверить будет ли хватать железа для дообучения моделей готовых из h-net семейства. Пока без твоей гипотезы, просто воспроизвести пайплайн. Мы волнуемся, что ресурсов может не хватить.
3) Обучение baseline-модели: дообучение готового checkpoint'а H-Net на контрастном 3-доменном корпусе без Entropy Head, чтобы получить воспроизводимую опорную точку по BPB, памяти и устойчивости обучения.
4) Разработка и интеграция Entropy Head — легковесного модуля, предсказывающего N для текущего окна на основе энтропии первых слоев.
5) Обучение адаптированной модели с использованием специализированной функции потерь (Adaptive Ratio Loss).
6) Анализ доменной адаптации: построение распределений предсказанного N для каждого из трех доменов, сравнение итоговой точности (BPB) и затрат видеопамяти с базовой моделью.


<!-- Текущий статус шага 1:
- Реализация находится в `scripts/data/build_contrastive_mini_dataset.py`.
- Конфигурация сборки находится в `configs/data/contrastive_mini.yaml`.
- Описание отдельной conda-среды находится в `envs/contrastive-mini-dataset.yml`.
- Итоговый корпус сохраняется в `data/processed/contrastive_mini/`.
- Краткий автоотчет сохраняется в `reports/data/generated/contrastive_mini/report.md`.

Как воспроизвести шаг 1:
```bash
conda env create -f envs/contrastive-mini-dataset.yml
conda run -n echo-contrastive-data python scripts/data/build_contrastive_mini_dataset.py --force
```

Текущий статус шага 2:
- Конфигурация проверки дообучения находится в `configs/training/hnet_finetune.yaml`.
- Training harness находится в `scripts/training/hnet_finetune.py`.
- Логи TensorBoard сохраняются в `runs/hnet_feasibility/`.
- Метрики и memory sweep сохраняются в `reports/training/generated/hnet_feasibility/`.
- Лучший checkpoint short-run сохраняется в `checkpoints/hnet_feasibility/`.
- Хронология действий ведется в `CHANGELOG.md`.
- Текущий blocker: `flash_attn`, `causal-conv1d` и `mamba_ssm` пока не установлены; `nvcc` добавлен через Python CUDA wheels, но сборку нужно повторять отдельно и с ограничением архитектуры под RTX 5060 Ti.

Основные команды шага 2:
```bash
conda run -n echo-contrastive-data python scripts/training/hnet_finetune.py --mode check-env
conda run -n echo-contrastive-data python scripts/training/hnet_finetune.py --mode prepare
ENV_NAME=echo-contrastive-data bash scripts/setup/install_hnet_cuda_extensions.sh
conda run -n echo-contrastive-data python scripts/training/hnet_finetune.py --mode sweep
conda run -n echo-contrastive-data python scripts/training/hnet_finetune.py --mode train
tensorboard --logdir runs/hnet_feasibility
```

Текущий статус шага 3:
- Конфигурация baseline-обучения находится в `configs/training/hnet_baseline.yaml`.
- Используется тот же harness `scripts/training/hnet_finetune.py`, но с отдельными директориями для baseline-артефактов.
- Логи TensorBoard сохраняются в `runs/hnet_baseline/`.
- Метрики baseline-обучения сохраняются в `reports/training/generated/hnet_baseline/`.
- Чекпоинты baseline сохраняются в `checkpoints/hnet_baseline/`.
- `best.pt` обновляется по лучшему `val/bpb`, `last.pt` сохраняется в конце прогона, а промежуточные `step_*.pt` сохраняются каждые 1000 шагов.
- В текущей реализации baseline — это fine-tune готового H-Net на смешанном корпусе из трех доменов; это практический baseline для последующего сравнения с Entropy Head.

Как воспроизвести шаг 3:
```bash
conda run -n echo-contrastive-data python scripts/training/hnet_finetune.py --config configs/training/hnet_baseline.yaml --mode train
/home/nalya/anaconda3/envs/echo-contrastive-data/bin/python -m tensorboard.main --logdir /home/nalya/homa/ECHO/runs/hnet_baseline --port 6006
```

Текущий статус шага 4:
- Реализация Entropy Head находится в `scripts/training/entropy_routing.py`.
- v18 использует residual compute: native H-Net routing, `boundary_mask`, `boundary_prob` и `selected_probs` остаются baseline-like, а Entropy Head предсказывает локальный `target_N` как gate для малого residual logits adapter.
- Идея v18: low `target_N` означает больше локальной коррекции/compute, high `target_N` означает почти baseline; это проверяет гипотезу entropy-conditioned compute без хрупкого вмешательства в chunk boundaries.
- Adapter zero-initialized, поэтому на старте модель почти baseline; сила residual path растет warmup'ом 1000 шагов.
- Диапазон v18: `target_N` в `[1.25, 2.8]`, `default_n: 1.8`, `residual_compute_strength: 0.25`, `residual_compute_max_rms_fraction: 0.08`.
- Конфигурация entropy-обучения находится в `configs/training/hnet_entropy.yaml`.
- v18-from-original стартует с исходного HF `hnet_1stage_L`, обучается 19000 шагов и сравнивается с валидным baseline `step_019000.pt`.
- Чекпоинты v18 сохраняются только на шагах `5000`, `10000`, `15000`, `19000`; baseline `step_020000.pt` локально поврежден, поэтому основное сравнение делается на 19k.
- Логи TensorBoard сохраняются в `runs/hnet_entropy_v18_residual_compute/`.
- Метрики entropy-обучения сохраняются в `reports/training/generated/hnet_entropy_v18_residual_compute/`.
- Чекпоинты entropy-обучения сохраняются в `checkpoints/hnet_entropy_v18_residual_compute/`.
- Для v18 ключевой sanity check: `entropy_compute/residual_compute_strength` должен выйти к `0.25`, `entropy_compute/residual_gate_mean` должен быть между 0 и 1, `entropy_compute/residual_applied_rms_ratio` должен быть маленьким, но ненулевым, а `val/loss` должен отделиться от baseline быстрее, чем v17.
- Для строгой проверки "лучше baseline или шум" используется paired held-out eval: `scripts/training/compare_hnet_checkpoints.py` прогоняет matched baseline и entropy checkpoint'ы на одних и тех же validation-батчах и сохраняет mean diff, paired SE и bootstrap 95% CI.

Как воспроизвести шаг 4:
```bash
python3 -m py_compile scripts/training/entropy_routing.py scripts/training/hnet_finetune.py scripts/training/test_entropy_routing.py scripts/training/compare_hnet_checkpoints.py
conda run -n echo-contrastive-data python scripts/training/test_entropy_routing.py
conda run -n echo-contrastive-data python scripts/training/hnet_finetune.py --config configs/training/hnet_entropy.yaml --mode smoke
conda run -n echo-contrastive-data python scripts/training/hnet_finetune.py --config configs/training/hnet_entropy.yaml --mode train
conda run -n echo-contrastive-data python scripts/training/compare_hnet_checkpoints.py --baseline-config configs/training/hnet_baseline.yaml --candidate-config configs/training/hnet_entropy.yaml --baseline-checkpoint checkpoints/hnet_baseline/hnet_1stage_L/step_019000.pt --candidate-checkpoint checkpoints/hnet_entropy_v18_residual_compute/hnet_1stage_L/step_019000.pt --batches-per-domain 200 --bootstrap-samples 5000 --output reports/training/generated/hnet_entropy_v18_residual_compute/checkpoint_pair_eval_step_019000.json
tensorboard --logdir runs/hnet_baseline:runs/hnet_entropy_v18_residual_compute
``` -->
