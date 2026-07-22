import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import random
from pathlib import Path
from model import CRNN
import albumentations as A

# =========================================
# 1. Настройка алфавита
# =========================================
ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ 0123456789.,:;!?->()pq%#№=+\"$"
char2idx = {char: idx + 1 for idx, char in enumerate(ALPHABET)}
idx2char = {idx: char for char, idx in char2idx.items()}
NUM_CLASSES = len(ALPHABET) + 1
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =========================================
# 2. Аугментация почерка
# =========================================
handwriting_transform = A.Compose([
    A.Affine(shear=(-10, 10), rotate=(-2, 2), p=0.5,
             mode=cv2.BORDER_CONSTANT, cval=255),
    A.GridDistortion(num_steps=5, distort_limit=0.1, p=0.2,
                     border_mode=cv2.BORDER_CONSTANT, cval=255),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, 
                               p=0.3),
    A.GaussianBlur(blur_limit=(3, 3), p=0.2),
])


def random_thickness(img):
    if random.random() < 0.2:
        kernel = np.ones((2, 2), np.uint8)
        if random.random() < 0.5:
            img = cv2.erode(img, kernel, iterations=1)
        else:
            img = cv2.dilate(img, kernel, iterations=1)
    return img


class HandwrittenDataset(Dataset):
    def __init__(self, image_paths, texts, img_height=32,
                 img_width=512, is_training=True):
        self.image_paths = image_paths
        self.texts = texts
        self.img_height = img_height
        self.img_width = img_width
        self.is_training = is_training

    def __len__(self):
        return len(self.image_paths)

    def resize_and_pad(self, img):
        h, w = img.shape
        aspect_ratio = w / h
        new_w = int(self.img_height * aspect_ratio)

        if new_w > self.img_width:
            img = cv2.resize(img, (self.img_width, self.img_height),
                             interpolation=cv2.INTER_AREA)
        else:
            img = cv2.resize(img, (new_w, self.img_height),
                             interpolation=cv2.INTER_AREA)
            pad_right = self.img_width - new_w
            img = cv2.copyMakeBorder(img, 0, 0, 0, pad_right,
                                     cv2.BORDER_CONSTANT, value=255)
        return img

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            img = np.full((self.img_height, self.img_width),
                          255, dtype=np.uint8)

        if self.is_training:
            img = random_thickness(img)
            transformed = handwriting_transform(image=img)
            img = transformed['image']
        img = self.resize_and_pad(img)
        img = img.astype(np.float32) / 255.0
        img = 1.0 - img
        img = torch.from_numpy(img).unsqueeze(0)
        text = self.texts[idx]
        encoded_text = [char2idx[char] for char in text if char in char2idx]
        encoded_text = torch.tensor(encoded_text, dtype=torch.long)
        return img, encoded_text


def collate_fn(batch):
    images, texts = zip(*batch)
    images = torch.stack(images)
    targets = torch.cat(texts)
    target_lengths = torch.tensor([len(t) for t in texts], dtype=torch.long)
    return images, targets, target_lengths


# =========================================
# 3. Обучение
# =========================================
if __name__ == "__main__":
    print(f"СМЕШАННОЕ Обучение будет происходить на: {device}")

    all_image_paths = []
    all_texts = []

    train_dir_synth = Path('synthetic_data')
    labels_file_synth = train_dir_synth / 'labels.txt'

    synth_count = 0
    if labels_file_synth.exists():
        with open(labels_file_synth, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    img_path = train_dir_synth / parts[0]
                    if img_path.exists():
                        all_image_paths.append(str(img_path))
                        all_texts.append(parts[1])
                        synth_count += 1

    train_dir_real = Path('train')
    labels_file_real = train_dir_real / 'labels.txt'

    real_paths = []
    real_txts = []
    if labels_file_real.exists():
        with open(labels_file_real, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    img_path = train_dir_real / parts[0]
                    if img_path.exists():
                        real_paths.append(str(img_path))
                        real_txts.append(parts[1])

    real_count = len(real_paths)

    if real_count > 0:
        multiplier = max(1, round(synth_count / real_count))
    else:
        multiplier = 1

    all_image_paths.extend(real_paths * multiplier)
    all_texts.extend(real_txts * multiplier)

    print(f"Загружено: Синтетики - {synth_count},"
          "Реальных (уникальных) - {real_count}")
    print(f"Реальные данные продублированы в {multiplier} раз. "
          "Всего в датасете: {len(all_image_paths)}")

    dataset_size = len(all_image_paths)
    val_size = max(1, int(0.1 * dataset_size))
    train_size = dataset_size - val_size

    indices = list(range(dataset_size))
    random.shuffle(indices)

    train_paths = [all_image_paths[i] for i in indices[:train_size]]
    train_txts = [all_texts[i] for i in indices[:train_size]]
    val_paths = [all_image_paths[i] for i in indices[train_size:]]
    val_txts = [all_texts[i] for i in indices[train_size:]]

    train_dataset = HandwrittenDataset(train_paths, train_txts,
                                       is_training=True)
    val_dataset = HandwrittenDataset(val_paths, val_txts,
                                     is_training=False)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True,
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False,
                            collate_fn=collate_fn)

    model = CRNN(img_channels=1, num_classes=NUM_CLASSES).to(device)
    print("Загрузка весов Фазы 2 (crnn_weights_final.pth)...")
    try:
        model.load_state_dict(torch.load('crnn_weights_final.pth',
                                         map_location=device,
                                         weights_only=True))
        print("Веса успешно загружены!")
    except FileNotFoundError:
        print("ВНИМАНИЕ: crnn_weights_final.pth не найден! Проверь имя файла.")
        exit(1)

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    num_epochs = 80
    save_interval = 10

    print(f"Начинаем ФАЗУ 3. Train: {train_size}, Val: {val_size}")

    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for images, targets, target_lengths in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            log_probs = model(images)
            input_lengths = torch.full(size=(images.size(0),),
                                       fill_value=log_probs.size(0),
                                       dtype=torch.long)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets, target_lengths in val_loader:
                images, targets = images.to(device), targets.to(device)
                log_probs = model(images)
                input_lengths = torch.full(size=(images.size(0),),
                                           fill_value=log_probs.size(0),
                                           dtype=torch.long)
                loss = criterion(log_probs, targets, input_lengths,
                                 target_lengths)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(f"Эпоха [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f}"
              "| Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'crnn_weights_phase3_best.pth')
            print(f"   -> Найдена лучшая модель! Сохранена"
                  "(Val Loss: {best_val_loss:.4f})")

        if (epoch + 1) % save_interval == 0:
            torch.save(model.state_dict(),
                       f'crnn_weights_phase3_epoch_{epoch+1}.pth')

    print(f"ФАЗА 3 завершена. Итоговая лучшая модель"
          "сохранена как 'crnn_weights_phase3_best.pth'")
