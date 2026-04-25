import random
from pathlib import Path

BASE = Path(r"e:\backgs\projets\Gender_judgment")

for folder_name in ("man", "woman"):
    folder = BASE / folder_name
    files = list(folder.iterdir())
    # 生成不重复的随机序号
    indices = list(range(len(files)))
    random.shuffle(indices)

    for i, f in enumerate(files):
        new_name = f"{indices[i]:05d}_{f.name}"
        f.rename(folder / new_name)

    print(f"{folder_name}/ 已打乱 {len(files)} 个文件")
