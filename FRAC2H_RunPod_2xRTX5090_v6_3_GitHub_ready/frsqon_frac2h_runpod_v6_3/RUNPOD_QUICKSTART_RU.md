# FRAC-2H v6.3: быстрый запуск на RunPod 2x RTX 5090

Репозиторий рассчитан на один pod с двумя RTX 5090, 234 GB RAM и рабочим
томом, смонтированным в `/workspace`.

## Команда 1: скачать и установить

Замените `OWNER/REPOSITORY` адресом вашего GitHub-репозитория:

```bash
git clone https://github.com/OWNER/REPOSITORY.git /workspace/frsqon-frac2h && cd /workspace/frsqon-frac2h && bash scripts/install_runpod.sh
```

Установщик:

- создаёт `/workspace/venvs/frsqon-frac2h`;
- устанавливает PyTorch 2.12.1 с CUDA 13.0;
- проверяет обе RTX 5090 и наличие `sm_120`;
- устанавливает проект;
- запускает весь CPU test suite.

## Команда 2: запустить всё обучение

```bash
cd /workspace/frsqon-frac2h && bash scripts/run_all.sh
```

Обе видеокарты выполняют разные независимые model/seed runs. Это не DDP:
внутри каждого научного запуска сохраняются одинаковые batch size, seed,
optimizer trajectory и число шагов.

Зафиксировано:

```text
TEACHER_STEPS=3000
FINAL_STEPS=2400
SCREEN_STEPS=450
FINAL_PREFIT_STEPS=300
SCREEN_PREFIT_STEPS=120
BATCH_SIZE=32
GRADIENT_ACCUMULATION_STEPS=2
FORCE_RETRAIN=false
SAVE_RESUME_CHECKPOINTS=false
ARCHIVE_RESUME_CHECKPOINTS=false
```

## Наблюдение

Во втором SSH-терминале:

```bash
cd /workspace/frsqon-frac2h && bash scripts/watch_status.sh
```

Или только логи:

```bash
cd /workspace/frsqon-frac2h && bash scripts/tail_logs.sh
```

Фоновый запуск вместо foreground:

```bash
cd /workspace/frsqon-frac2h && bash scripts/run_detached.sh
```

## Результаты

Главный отчёт:

```text
/workspace/frsqon_runs/frsqon_frac2h_wikitext103_runpod_v6_3/analysis/FINAL_REPORT.md
```

Итоговый воспроизводимый архив:

```text
/workspace/frsqon_artifacts/frsqon_frac2h_wikitext103_runpod_v6_3_complete_artifact.zip
```

Повторный запуск безопасен: завершённые и полностью валидные runs пропускаются.
Незавершённый или несовместимый run переносится в `quarantine` и начинается
заново, поскольку resume-checkpoints по требованию отключены.
