# 🔥 Fire & Smoke Detection AI

YOLOv8-based система раннего обнаружения пожара и дыма с веб-интерфейсом.

---

## 📁 Структура проекта

```
fire_detection/
├── train.py          ← скрипт обучения
├── app.py            ← веб-интерфейс Flask
├── requirements.txt
├── data/             ← твой датасет (скопируй сюда)
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml
└── runs/             ← создаётся автоматически после обучения
    └── train/
        └── fire_smoke_v1/
            └── weights/
                ├── best.pt    ← лучшая модель ✅
                └── last.pt
```

---

## ⚙️ Установка

```bash
# 1. Создай виртуальное окружение (рекомендуется)
python -m venv venv
source venv/bin/activate       # Linux/Mac
venv\Scripts\activate          # Windows

# 2. Установи зависимости
pip install -r requirements.txt
```

> **GPU (рекомендуется):** убедись, что установлен CUDA и PyTorch с поддержкой GPU.
> Проверка: `python -c "import torch; print(torch.cuda.is_available())"`

---

## 📂 Подготовка датасета

Скопируй свой датасет в папку `data/` рядом со скриптами:

```
fire_detection/
└── data/
    ├── train/images/  ← тренировочные картинки
    ├── train/labels/  ← YOLO .txt аннотации
    ├── val/images/
    ├── val/labels/
    ├── test/images/
    ├── test/labels/
    └── data.yaml
```

Проверь `data/data.yaml` — там должно быть примерно так:
```yaml
path: .            # или абсолютный путь к data/
train: train/images
val:   val/images
test:  test/images

nc: 2
names: ['fire', 'smoke']
```

---

## 🚀 Обучение

```bash
python train.py
```

Параметры можно изменить в начале `train.py`:

| Параметр | По умолчанию | Описание |
|----------|-------------|----------|
| `MODEL`  | `yolov8n.pt` | Размер модели: n/s/m/l/x |
| `EPOCHS` | `50` | Количество эпох |
| `BATCH`  | `16` | Размер батча |
| `DEVICE` | `"0"` | `"0"` = GPU, `"cpu"` = ЦПУ |

**Выбор размера модели:**
- `yolov8n` — nano, быстрая, для слабых GPU (< 4 GB VRAM)
- `yolov8s` — small, баланс скорость/точность ✅
- `yolov8m` — medium, точнее, нужно > 6 GB VRAM
- `yolov8l/x` — максимальная точность, нужно > 10 GB VRAM

После обучения модель будет в: `runs/train/fire_smoke_v1/weights/best.pt`

---

## 🌐 Запуск веб-интерфейса

```bash
python app.py --model runs/train/fire_smoke_v1/weights/best.pt
```

Открой браузер: **http://localhost:5000**

### Параметры запуска:
```bash
python app.py --model path/to/best.pt --conf 0.4 --port 8080
```

| Аргумент | По умолчанию | Описание |
|---------|-------------|----------|
| `--model` | `runs/train/fire_smoke_v1/weights/best.pt` | Путь к модели |
| `--conf` | `0.35` | Порог уверенности (0.1–0.9) |
| `--port` | `5000` | Порт сервера |

---

## 🖥️ Возможности веб-интерфейса

- 📁 Загрузка изображения (drag & drop или выбор файла)
- 📷 Поддержка веб-камеры (снимает кадр и анализирует)
- 🎚️ Регулировка порога уверенности прямо в браузере
- 🔥 Визуальные боксы с подписями на изображении
- 📊 Статистика: количество объектов, время инференса
- 🚨 Алерт при обнаружении огня/дыма

---

## 📈 Ожидаемые метрики (на датасете 3 ГБ)

| Метрика | Ожидаемый результат |
|---------|-------------------|
| mAP50   | 0.85 – 0.95 |
| Precision | 0.88 – 0.95 |
| Recall    | 0.82 – 0.92 |
| Время инференса (GPU) | 5–15 мс |
| Время инференса (CPU) | 50–200 мс |

---

## ❓ Частые проблемы

**`CUDA out of memory`** → уменьши `BATCH` до 8 или 4 в `train.py`

**`Модель не найдена`** → сначала запусти `python train.py`

**`data.yaml: путь не найден`** → убедись что папка `data/` находится рядом с `train.py`, или укажи абсолютный путь в `DATA_YAML`

**Плохая точность** → увеличь `EPOCHS` до 100, попробуй `yolov8s.pt` вместо `yolov8n.pt`
