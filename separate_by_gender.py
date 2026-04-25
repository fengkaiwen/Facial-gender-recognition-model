import shutil
from pathlib import Path

BASE = Path(r"e:\backgs\projets\Gender judgment")
SRC = BASE / "UTKFace"
MAN = BASE / "man"
WOMAN = BASE / "woman"

MAN.mkdir(exist_ok=True)
WOMAN.mkdir(exist_ok=True)

total = 0
skipped_age = 0
skipped_other = 0
male_count = 0
female_count = 0

for f in SRC.iterdir():
    if not f.is_file():
        continue
    if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        continue

    total += 1
    name = f.stem  # handles .jpg.chip.jpg -> stem is everything before last .jpg
    parts = name.split("_")
    if len(parts) < 2:
        skipped_other += 1
        continue

    try:
        age = int(parts[0])
        gender = int(parts[1])
    except ValueError:
        skipped_other += 1
        continue

    if age < 10 or age > 60:
        skipped_age += 1
        continue

    dest = MAN if gender == 0 else WOMAN
    shutil.copy2(f, dest / f.name)
    if gender == 0:
        male_count += 1
    else:
        female_count += 1

print(f"总文件数: {total}")
print(f"年龄筛选跳过(非10-60岁): {skipped_age}")
print(f"其他跳过(非图片/格式异常): {skipped_other}")
print(f"已复制 - 男性: {male_count}, 女性: {female_count}")
print(f"合计复制: {male_count + female_count}")
