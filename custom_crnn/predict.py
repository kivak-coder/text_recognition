import torch
import cv2
import numpy as np
import math
import difflib
from pathlib import Path
from model import CRNN
from pyctcdecode import build_ctcdecoder

# =========================================
# 1. Настройки, Алфавит и Устройство
# =========================================
ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ 0123456789.,:;!?->()pq%#№=+\"$"
NUM_CLASSES = len(ALPHABET) + 1
CTC_LABELS = [""] + list(ALPHABET)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Обработка будет производиться на: {device}")


# =========================================
# 2. Инициализация декодера
# =========================================
def load_decoder():
    print("Инициализация Beam Search декодера...")
    decoder = build_ctcdecoder(
        labels=CTC_LABELS,
        unigrams=None
    )
    return decoder


# =========================================
# 3. Пост-процессинг по словарю
# =========================================
def lexicon_post_processing(text, dictionary_path='russian.utf-8'):
    if not Path(dictionary_path).exists():
        print(f"ВНИМАНИЕ: Словарь {dictionary_path} не найден."
              "Коррекция слов пропущена.")
        return text

    with open(dictionary_path, 'r', encoding='utf-8') as f:
        vocab = set(line.strip().lower() for line in f if line.strip())

    words = text.split()
    corrected_words = []

    for word in words:
        clean_word = "".join(c for c in word if c.isalnum()).lower()
        if not clean_word:
            corrected_words.append(word)
            continue

        if clean_word in vocab:
            corrected_words.append(word)
        else:
            matches = difflib.get_close_matches(clean_word, list(vocab),
                                                n=1, cutoff=0.7)
            if matches:
                match = matches[0]

                if word[0].isupper():
                    match = match.capitalize()

                prefix = "".join(c for c in word if not c.isalnum()
                                 and word.startswith(c))
                suffix = "".join(c for c in word if not c.isalnum()
                                 and word.endswith(c))

                corrected_words.append(prefix + match + suffix)
            else:
                corrected_words.append(word)

    return " ".join(corrected_words)


# =========================================
# 4. ПРЕПРОЦЕССИНГ
# =========================================
def preprocess_crop(crop, img_height=32, line_idx=0):
    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop

    _, thresh = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        gray = gray[max(0, y-2):min(gray.shape[0], y+h+2),
                    max(0, x-2):min(gray.shape[1], x+w+2)]

    h, w = gray.shape
    if h == 0 or w == 0:
        return torch.zeros((1, 1, img_height, 32)).to(device)

    scale = img_height / h
    new_w = int(w * scale)

    new_w = max(8, math.ceil(new_w / 8) * 8)

    img_resized = cv2.resize(gray, (new_w, img_height),
                             interpolation=cv2.INTER_AREA)

    img_final = img_resized.astype(np.float32) / 255.0
    img_final = 1.0 - img_final

    cv2.imwrite(f'debug_line_{line_idx+1}.png', img_resized)

    return torch.from_numpy(img_final).unsqueeze(0).unsqueeze(0).to(device)


# =========================================
# 5. Сегментация
# =========================================
def segment_lines(image_path, debug=True):
    original_img = cv2.imread(image_path)
    if original_img is None:
        raise FileNotFoundError(f"Не удалось открыть"
                                "изображение: {image_path}")

    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    row_sums = np.sum(thresh, axis=1) // 255
    lines_coor = []
    in_line = False
    start_y = 0
    threshold_value = 20

    for y, count in enumerate(row_sums):
        if count > threshold_value and not in_line:
            in_line = True
            start_y = y
        elif count <= threshold_value and in_line:
            in_line = False
            end_y = y
            if end_y - start_y > 10:
                lines_coor.append((start_y, end_y))

    if in_line:
        lines_coor.append((start_y, len(row_sums)))

    crops = []
    debug_img = original_img.copy() if debug else None

    for idx, (y1, y2) in enumerate(lines_coor):
        padding = 5
        y1_pad = max(0, y1 - padding)
        y2_pad = min(original_img.shape[0], y2 + padding)

        crop = original_img[y1_pad:y2_pad, 0:original_img.shape[1]]
        crops.append(crop)

        if debug:
            cv2.line(debug_img, (0, y1_pad), (original_img.shape[1], y1_pad),
                     (0, 0, 255), 2)
            cv2.line(debug_img, (0, y2_pad), (original_img.shape[1], y2_pad),
                     (0, 255, 0), 2)
            cv2.putText(debug_img, f"Line {idx+1}", (10, y1_pad + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    if debug:
        cv2.imwrite('debug_segmentation.png', debug_img)

    return crops


# =========================================
# 6. Основной конвейер
# =========================================
def recognize_document(image_path,
                       model_path='custom_crnn/crnn_weights_phase3_best.pth',
                       dict_path='russian.utf-8'):
    print(f"Инициализация весов нейросети из {model_path}...")
    model = CRNN(img_channels=1, num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device,
                                     weights_only=True))
    model.eval()

    decoder = load_decoder()

    print("Нарезка скана методом проекционных профилей...")
    crops = segment_lines(image_path, debug=True)

    with open('recognized_text2.txt', 'w', encoding='utf-8') as f:
        f.write("=== ИТОГОВЫЙ ТЕКСТ ДОКУМЕНТА ===\n")

        with torch.no_grad():
            for i, crop in enumerate(crops):
                img_tensor = preprocess_crop(crop, line_idx=i)

                log_probs = model(img_tensor)
                logits = log_probs[:, 0, :].cpu().numpy()
                raw_beam_text = decoder.decode(logits)
                corrected_text = lexicon_post_processing(raw_beam_text,
                                                         dict_path)

                print(f"Строка {i+1}:")
                print(f"  [Beam]   : {raw_beam_text}")
                print(f"  [Lexicon]: {corrected_text}\n")

                f.write(f"Строка {i+1}: {corrected_text}\n")

    print(f"Результат сохранён в файл 'recognized_text.txt'")


if __name__ == '__main__':
    weights_file = 'custom_crnn/crnn_weights_phase3_best.pth'
    full_scan_image = 'custom_crnn/test10.png'
    dictionary_file = 'custom_crnn/russian.utf-8'

    recognize_document(full_scan_image, weights_file, dictionary_file)
