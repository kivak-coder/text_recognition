import json
import os
from PIL import Image
from tqdm import tqdm

# ---------- НАСТРОЙКИ ----------
JSON_PATH = "project_full.json"                     # твой экспортированный JSON
SCANS_DIR = r"C:\Users\user\AppData\Local\label-studio\label-studio\media\upload\1"   # папка со сканами
OUTPUT_DIR = "train"                           # сюда сохраним вырезанные строки
PADDING = 5                                    # отступ в пикселях вокруг строки
# --------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

counter = 1
for task in tqdm(data, desc="Обработка сканов"):
    # Имя файла скана (из поля data.ocr убираем /data/upload/...)
    # В JSON хранится как "ocr":"\/data\/upload\/1\/filename.png"
    ocr_path = task["data"]["ocr"]
    # Извлекаем только имя файла (после последнего /)
    filename = ocr_path.split("/")[-1]
    # Декодируем URL-кодированные символы (если есть %D0%BA и т.п.)
    from urllib.parse import unquote
    filename = unquote(filename)
    
    scan_path = os.path.join(SCANS_DIR, filename)
    if not os.path.exists(scan_path):
        print(f"Пропущен {filename} — нет в папке {SCANS_DIR}")
        continue
    
    try:
        scan_img = Image.open(scan_path)
    except Exception as e:
        print(f"Ошибка открытия {scan_path}: {e}")
        continue
    
    # Получаем размеры оригинала (они могут отличаться от реальных, но обычно совпадают)
    # Лучше использовать реальные размеры скана
    orig_w, orig_h = scan_img.size
    
    # Проходим по аннотациям (здесь только одна аннотация completed)
    for annotation in task["annotations"]:
        results = annotation["result"]
        # Группируем bbox и transcription по id
        groups = {}
        for r in results:
            r_id = r["id"]
            if r_id not in groups:
                groups[r_id] = {}
            if r["type"] == "rectangle":
                groups[r_id]["bbox"] = r["value"]
                # также сохраним original_width/height (они в r)
                groups[r_id]["orig_w"] = r.get("original_width", orig_w)
                groups[r_id]["orig_h"] = r.get("original_height", orig_h)
            elif r["type"] == "textarea":
                groups[r_id]["text"] = r["value"]["text"][0]  # text - список, берём первый элемент
        
        for group_id, group in groups.items():
            if "bbox" not in group or "text" not in group:
                continue
            bbox = group["bbox"]
            text = group["text"]
            # bbox в процентах (0-100)
            x_pct = bbox["x"]
            y_pct = bbox["y"]
            w_pct = bbox["width"]
            h_pct = bbox["height"]
            
            # Используем реальные размеры скана для вычисления пикселей
            w_px = (w_pct / 100.0) * orig_w
            h_px = (h_pct / 100.0) * orig_h
            x_px = (x_pct / 100.0) * orig_w
            y_px = (y_pct / 100.0) * orig_h
            
            # Добавляем отступы, но не выходим за границы
            x1 = max(0, int(x_px - PADDING))
            y1 = max(0, int(y_px - PADDING))
            x2 = min(orig_w, int(x_px + w_px + PADDING))
            y2 = min(orig_h, int(y_px + h_px + PADDING))
            
            cropped = scan_img.crop((x1, y1, x2, y2))
            
            # Сохраняем изображение
            img_name = f"img_{counter:05d}.png"
            txt_name = f"img_{counter:05d}.txt"
            img_path = os.path.join(OUTPUT_DIR, img_name)
            txt_path = os.path.join(OUTPUT_DIR, txt_name)
            
            cropped.save(img_path)
            with open(txt_path, "w", encoding="utf-8") as txt_file:
                txt_file.write(text)
            
            counter += 1

print(f"Готово! Создано {counter-1} примеров в папке {OUTPUT_DIR}")
