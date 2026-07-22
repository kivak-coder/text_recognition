import os

TRAIN_DIR = 'custom_crnn/train'  

gt_lines = []
for fname in os.listdir(TRAIN_DIR):
    if fname.endswith('.png'):
        base = fname[:-4]          
        txt_file = base + '.txt'
        txt_path = os.path.join(TRAIN_DIR, txt_file)
        if os.path.exists(txt_path):
            with open(txt_path, 'r', encoding='utf-8') as f:
                text = f.read().strip()  
            if text:
                gt_lines.append(f"{fname}\t{text}")
            else:
                print(f"ВНИМАНИЕ: пустой файл {txt_file}, пропускаю")
        else:
            print(f"ВНИМАНИЕ: для {fname} нет парного txt, пропускаю")

gt_path = os.path.join(TRAIN_DIR, 'gt.txt')
with open(gt_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(gt_lines))

print(f"Готово! Создан {gt_path} с {len(gt_lines)} записями.")