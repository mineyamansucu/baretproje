from pathlib import Path
import re

root = Path("dataset")
yaml_path = root / "data.yaml"

if not yaml_path.exists():
    print("HATA: dataset/data.yaml bulunamadi!")
    raise SystemExit(1)

yaml_text = yaml_path.read_text(encoding="utf-8")
names = {}
for line in yaml_text.splitlines():
    m = re.match(r"^\s*(\d+)\s*:\s*(.+?)\s*$", line)
    if m:
        names[int(m.group(1))] = m.group(2).strip("'\"")

if not names:
    m = re.search(r"names\s*:\s*\[([^\]]+)\]", yaml_text)
    if m:
        items = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
        names = {i: v for i, v in enumerate(items)}

print("Tanimli siniflar:", names)
if not names:
    print("UYARI: data.yaml icinde sinif (names) okunamadi!")

img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
splits = {}

for split in ("train", "val"):
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"

    imgs = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in img_exts} if img_dir.exists() else {}
    lbls = {p.stem: p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt"} if lbl_dir.exists() else {}
    splits[split] = set(imgs.keys())

    print(f"\n[{split}] Fotograf: {len(imgs)} | Etiket (.txt): {len(lbls)}")

    eksik_etiket = set(imgs) - set(lbls)
    fazla_etiket = set(lbls) - set(imgs)
    if eksik_etiket:
        print("  UYARI - Etiketi eksik fotograflar:", sorted(eksik_etiket))
    if fazla_etiket:
        print("  UYARI - Fotografi olmayan etiketler:", sorted(fazla_etiket))

    for lbl_path in lbls.values():
        for line_no, line in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                print(f"  HATA ({lbl_path.name}:{line_no}): 5 deger olmali -> {line}")
                continue
            cls_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            if cls_id not in names:
                print(f"  HATA ({lbl_path.name}:{line_no}): Sinif {cls_id} data.yaml icinde yok!")
            if any(not (0.0 <= c <= 1.0) for c in coords):
                print(f"  HATA ({lbl_path.name}:{line_no}): Koordinatlar 0-1 disinda -> {coords}")

ortak = splits["train"] & splits["val"]
if ortak:
    print("\nUYARI (Veri Sizintisi!): Hem train hem val icinde olan dosyalar:", sorted(ortak))
else:
    print("\nHarika! Train ve val arasinda cakisan dosya yok.")