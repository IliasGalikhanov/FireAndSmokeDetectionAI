from ultralytics import YOLO
import yaml, os, sys
from pathlib import Path

# ─── НАСТРОЙКИ ────────────────────────────────────────────────────────────────
DATA_YAML   = "archive/data.yaml"
MODEL       = "yolov8s.pt"       
EPOCHS      = 100
IMG_SIZE    = 640
BATCH       = 16             
PROJECT     = "runs/train"
NAME        = "fire_smoke_v2"
DEVICE      = 0                
# ──────────────────────────────────────────────────────────────────────────────


def check_data_yaml(path: str) -> dict:
    """Проверяем data.yaml и при необходимости исправляем пути."""
    p = Path(path)
    if not p.exists():
        sys.exit(f"[ERROR] Файл не найден: {p.resolve()}")

    with open(p) as f:
        cfg = yaml.safe_load(f)

    print("\n📋 data.yaml содержимое:")
    for k, v in cfg.items():
        print(f"   {k}: {v}")

    
    data_dir = p.parent.resolve()
    for split in ("train", "val", "test"):
        if split in cfg:
            raw = cfg[split]
            full = (data_dir / raw).resolve() if not Path(raw).is_absolute() else Path(raw)
            if not full.exists():
                print(f"[WARN] Путь для '{split}' не найден: {full}")
            else:
                print(f"[OK]  '{split}' → {full}")

    return cfg


def train():
    print("=" * 60)
    print("  🔥 Fire & Smoke Detection — Training YOLOv8")
    print("=" * 60)

    cfg = check_data_yaml(DATA_YAML)
    nc  = cfg.get("nc", "?")
    names = cfg.get("names", [])
    print(f"\n✅ Классов: {nc} → {names}\n")

    model = YOLO(MODEL)
    print(f"✅ Модель загружена: {MODEL}\n")

    # ─── ОБУЧЕНИЕ ─────────────────────────────────────────────────────────────
    results = model.train(
        data      = DATA_YAML,
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH,
        project   = PROJECT,
        name      = NAME,
        device    = DEVICE,
        patience  = 15,          # early stopping
        save      = True,
        plots     = True,
        verbose   = True,
        # аугментация — помогает при небольшом датасете
        hsv_h     = 0.015,
        hsv_s     = 0.7,
        hsv_v     = 0.4,
        flipud    = 0.1,
        fliplr    = 0.5,
        mosaic    = 1.0,
        mixup     = 0.1,
    )

    # ─── РЕЗУЛЬТАТЫ ───────────────────────────────────────────────────────────
    best_model = Path(PROJECT) / NAME / "weights" / "best.pt"
    print("\n" + "=" * 60)
    print("  ✅ Обучение завершено!")
    print(f"  📁 Лучшая модель: {best_model.resolve()}")
    print("=" * 60)

    # ─── ВАЛИДАЦИЯ ────────────────────────────────────────────────────────────
    print("\n📊 Запуск валидации на test-сете...")
    val_model = YOLO(str(best_model))
    metrics = val_model.val(data=DATA_YAML, split="test", imgsz=IMG_SIZE, device=DEVICE)
    print(f"\n   mAP50   : {metrics.box.map50:.4f}")
    print(f"   mAP50-95: {metrics.box.map:.4f}")
    print(f"   Precision: {metrics.box.mp:.4f}")
    print(f"   Recall   : {metrics.box.mr:.4f}")

    return str(best_model)


if __name__ == "__main__":
    best = train()
    print(f"\n🚀 Запусти веб-интерфейс:\n   python app.py --model {best}\n")
