# AkylAI wake word — объединённая версия

Детектор слова **«Акылай»** для колонки AkylAI. Собран из трёх источников, у каждого своя роль:

| Источник | Что взято |
|---|---|
| [Akylai_SS_GRun_client](https://github.com/simonlobgromov/Akylai_SS_GRun_client) (прошивка колонки) | Silero VAD перед моделью, потоковая логика (окно, шаг 80 мс, порог подряд), идея CRNN + attention → голова `gru`, выравнивание громкости (опция), старая модель как baseline |
| [openww-AkylAi](https://github.com/thezholdoshbekov/openww-AkylAi) (openWakeWord) | предобученные признаки (melspectrogram + speech embedding), рецепт аугментации «звук колонки», формат ONNX `[1,16,96]`, выводы из журнала обучения, `akylai_real.onnx` как baseline |
| [GigaAM-Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) (распознавание речи, есть кыргызский) | вторая ступень проверки, поиск ошибок разметки, проверка найденных ложных срабатываний |

## Как работает детектор

```
микрофон ─► Silero VAD ─► признаки openWakeWord ─► маленькая голова (gru/dnn) ─► [GigaAM] ─► «Акылай!»
            есть речь?     2 с звука → 16×96         вероятность 0..1          что сказано?
```

1. **VAD** пропускает дальше только речь — меньше нагрузки и ложных срабатываний на шум.
2. **Голова** (~60 тыс. параметров) каждые 80 мс оценивает последние 2 секунды.
3. Если вероятность держится выше порога `patience` шагов подряд — срабатывание.
4. **GigaAM (опционально)**: при срабатывании распознаёт эти 2 секунды в текст. Если там не «акылай» (а «кулай», «алтынай»…), срабатывание отменяется. GigaAM большая (0,8 млрд параметров), поэтому запускается только на кандидатах.

## Быстрый старт

```bash
pip install -r requirements.txt
export HF_TOKEN=hf_...                       # токен с доступом к датасетам
python scripts/00_download_models.py         # признаки, VAD, две старые модели
python scripts/01_download_data.py           # датасеты HF -> work/clips + metadata.csv
python scripts/02_clean_and_split.py         # очистка + разбиение по голосам
python scripts/04_extract_features.py        # аугментация + признаки (долго, лучше GPU)
python scripts/05_train.py --name gru_v1     # обучение -> work/runs/gru_v1/akylai.onnx
python scripts/06_evaluate.py --models "work/runs/*/akylai.onnx"   # сравнение со старыми моделями
```

Проще всего — в Google Colab: `notebooks/akylai_colab.ipynb` (все шаги по порядку, данные хранятся на Google Drive).

## Для команды: быстрый старт

Чтобы результаты `06_evaluate` можно было сравнивать между собой, у всех должен быть **один и тот же**
train/val/test. Готовая таблица лежит в репозитории — `splits/metadata.csv`; её подкладывает
`use_shared_split.py` **вместо** шага 02.

```bash
git clone https://github.com/Erzhan0011/akylai-wakeword
cd akylai-wakeword
pip install -r requirements.txt
export HF_TOKEN=hf_...            # свой токен
export HF_HUB_DISABLE_XET=1       # если скачивание висит
python scripts/00_download_models.py
python scripts/01_download_data.py --datasets KaniTTS-research-team/wake-word-metadata-akylai-dataset-v2
python scripts/make_noise.py
python scripts/01_download_data.py --local-dir work/noise --label -1 --kind background --real 0
python scripts/use_shared_split.py      # вместо 02_clean_and_split.py!
python scripts/04_extract_features.py
python scripts/05_train.py --name <имя>_v1
python scripts/06_evaluate.py --models "work/runs/*/akylai.onnx"
```

**Шаг `02_clean_and_split.py` не запускать.** Он пересчитывает разбиение по голосам, которые нашлись
именно на вашей машине, — тест станет другим, и числа будет не с чем сравнивать.

`use_shared_split.py` копирует `splits/metadata.csv` в `work/clips/metadata.csv` (старую таблицу
сохраняет как `work/clips/metadata.backup.csv`), проверяет, что все клипы из таблицы есть на диске,
и печатает, сколько строк найдено, сколько нет и какую команду запустить, чтобы докачать нехватку.

Пути клипов воспроизводимы: `01_download_data.py` нумерует строки внутри каждого parquet-шарда по
порядку (`<датасет>/<шард>/0000123.wav`), а `make_noise.py` работает с фиксированным seed — у всех
получаются те же имена файлов и то же содержимое. Это проверяется тестом `tests/test_smoke.py`.

## Все скрипты

| Скрипт | Что делает |
|---|---|
| `00_download_models.py` | скачивает признаки openWakeWord, Silero VAD и две старые модели |
| `01_download_data.py` | HF-датасеты (KaniTTS v2, Simonlob live, kyrgyz-ai V4) → wav; `--local-dir` добавляет свои записи |
| `02_clean_and_split.py` | убирает брак; разбиение train/val/test **по голосам** (ECAPA); `--gigaam-check` ищет ошибки разметки |
| `03_make_tts.py` | синтез «Акылай» и похожих слов: `espeak`, `mms` (facebook/mms-tts-kir) или своя функция (KaniTTS) |
| `04_extract_features.py` | окна по 2 с, аугментация (шум, эхо, звук колонки, тихий голос, клиппинг, 8 кГц), признаки |
| `05_train.py` | обучает голову `gru` или `dnn`, выбирает лучший шаг по полноте при заданной доле ложных, экспорт ONNX |
| `06_evaluate.py` | наши модели против старых: чистый звук и 10 «злых» условий, ложные срабатывания в час, `--verifier` для GigaAM |
| `07_mine_false_positives.py` | гоняет модель по длинным записям, собирает ложные срабатывания как новые негативы (`--gigaam` проверяет каждое) |
| `08_calibrate_verifier.py` | проверяет, как GigaAM отличает «акылай» от похожих слов, помогает выбрать порог |
| `09_split_words.py` | видео с YouTube (yt-dlp) или свой файл → распознавание (mms-1b-all) → отдельные слова: похожие имена → `confusable`, остальные → `negative` |
| `akylai_voices.py` | много голосов: опорные клипы Emolia → клон голоса AkylAI → синтез фраз (нужен `AKYLAI_API_KEY`), нарезка по словам GigaAM; см. `docs/akylai_voices.md` |
| `fetch_fleurs.py` | живая кыргызская речь google/fleurs (`ky_kg`) как негативы, фразы с «акылай» пропускаются |
| `make_noise.py` | синтетический фон (белый/розовый/коричневый шум, гул сети, «музыка»), фиксированный seed |
| `prep_real_noise.py` | свои записи шума (любое аудио/видео из `work/real_noise/`) → клипы по 15 с для фона |
| `use_shared_split.py` | подкладывает общее разбиение `splits/metadata.csv` вместо шага `02` |
| `demo_mic.py` | живая проверка с микрофона |

Все настройки — в `configs/default.yaml`. Свой конфиг: `--config my.yaml` (перекрывает только указанные поля).

## Использование в тестовом коде организатора

```python
from akylai.detector import WakeWordDetector

det = WakeWordDetector("work/runs/gru_v1/akylai.onnx")            # + verifier=True для GigaAM

# как get_proba() в прошивке колонки: клип 16 кГц float32 -> вероятность
p = det.get_proba(audio)

# поток: подаём куски по 1280 сэмплов (80 мс)
for chunk in stream:
    ev = det.process(chunk)          # {"score", "vad", "fired", "text"}
    if ev["fired"]:
        ...
```

ONNX-модель также совместима с обычной библиотекой openWakeWord и `device_detect.py` из openww-AkylAi (вход `[1,16,96]`, выход — вероятность).

## Деление работы на троих

1. **Данные** — `01`, `02` (+ `--gigaam-check`), `03` (TTS: новые голоса и трудные негативы), сбор шумов и записей.
2. **Модель** — `04`, `05`: настройки аугментации, `gru` vs `dnn`, размер, число шагов.
3. **Проверка и вторая ступень** — `06`, `07`, `08`: тест, сравнение со старыми моделями, GigaAM, поиск ошибок, встраивание в тестовый код.

Общие правила: тест (`split=test`) один на всех и не меняется; результаты — из `work/reports/*/summary.md`.

## Что проверено, а что нет

- **Проверено здесь полностью на синтетических данных** (кыргызский голос espeak + шумы): скачивание моделей, TTS, очистка, признаки (совпадают с openWakeWord до бита), обучение обеих голов, экспорт ONNX, потоковый детектор, обе старые модели, оценка со всеми условиями, поиск ложных срабатываний, тесты (`pytest tests`).
- **Не запускалось здесь**: скачивание реальных датасетов и GigaAM — в среде сборки не было доступа к Hugging Face. Код для них написан по описаниям датасетов и модели; при первом запуске проверьте шаги `01` и `08`. Если GigaAM не примет тег языка `ky`, код сам переключится на `auto`.
- Цифры на синтетике ничего не говорят о качестве на живых голосах — запускайте `06` на настоящем тесте.
