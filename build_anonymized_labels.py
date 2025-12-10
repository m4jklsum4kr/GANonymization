import os
import csv
from pathlib import Path

from tqdm import tqdm


def main(root_dir: str = "anonymized_images") -> None:
    root = Path(root_dir)
    images = sorted([p for p in root.glob("*.jpg")])
    if not images:
        raise SystemExit(f"No .jpg files found in {root}")

    # Heuristic: subject is the second token in the filename, e.g.
    # 0_004_01_01_o_m_a_a.jpg -> subject '004'
    # 0_KA_01_AN1_39.jpg      -> subject 'KA'
    # Group images by subject id
    by_subject = {}
    for img in images:
        name = img.stem  # without extension
        parts = name.split("_")
        if len(parts) < 2:
            raise RuntimeError(f"Unexpected filename format: {img.name}")
        subject = parts[1]
        by_subject.setdefault(subject, []).append(img)

    # Ensure deterministic ordering per subject
    for subject_imgs in by_subject.values():
        subject_imgs.sort()

    # Unique sorted subject labels
    unique_subjects = sorted(by_subject.keys())

    labels_path = root / "labels.csv"
    # LabeledDataset expects: image_path,label,split,<one column per class>
    fieldnames = ["image_path", "label", "split"] + unique_subjects
    with labels_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # Create train/ and val/ directories (LabeledDataset expects .../train and .../val)
        train_dir = root / "train"
        val_dir = root / "val"
        train_dir.mkdir(exist_ok=True)
        val_dir.mkdir(exist_ok=True)

        total_rows = 0
        for subject, subject_imgs in by_subject.items():
            n = len(subject_imgs)
            # Simple split: first half -> train (split 0), second half -> val (split 1)
            split_idx = max(1, n // 2)  # ensure at least one train sample per subject
            train_imgs = subject_imgs[:split_idx]
            val_imgs = subject_imgs[split_idx:]
            if not val_imgs:
                # if only one image, use it for val rather than leaving val empty
                val_imgs = train_imgs
                train_imgs = []

            for img in train_imgs:
                row = {fn: 0 for fn in fieldnames}
                row["image_path"] = img.name
                row["label"] = subject
                row["split"] = 0  # TRAIN
                row[subject] = 1
                writer.writerow(row)
                target = train_dir / img.name
                if not target.exists():
                    target.write_bytes(img.read_bytes())
                total_rows += 1

            for img in val_imgs:
                row = {fn: 0 for fn in fieldnames}
                row["image_path"] = img.name
                row["label"] = subject
                row["split"] = 1  # VALIDATION
                row[subject] = 1
                writer.writerow(row)
                target = val_dir / img.name
                if not target.exists():
                    target.write_bytes(img.read_bytes())
                total_rows += 1

    print(f"Wrote {total_rows} entries to {labels_path}")
    print(f"Copied images to {train_dir} and {val_dir}")


if __name__ == "__main__":
    main()
