"""
pseudo_labeler.py — Generate baseline OCR labels for the training dataset.

Improvements over original:
  • Resumable: skips images already present in the CSV (safe to re-run).
  • Confidence filtering: flags words with average confidence < 0.55 as LOW_CONF
    so reviewers know which rows need extra attention.
  • Progress bar with ETA.
  • Summary report at the end (total / readable / low-conf / error counts).

IMPORTANT: The output CSV (labels.csv) MUST be manually reviewed and corrected
before running train_custom_ocr.py. OCR errors in the labels will degrade the
trained model's accuracy.
"""

import os
import csv
import time
import statistics
from pathlib import Path
from ocr_extractor import extract_prescription_text

DATA_DIR   = r"c:\PROGRAMING PROBLEMS\AI-ML\medical pricription\data"
OUTPUT_CSV = os.path.join(DATA_DIR, "labels.csv")

# Words below this average confidence are flagged LOW_CONF for manual review
LOW_CONF_THRESHOLD = 0.55

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}


def _load_existing_labels(csv_path: str) -> set:
    """Return the set of filenames already present in the CSV (for resume support)."""
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                done.add(row.get("file_name", ""))
    return done


def _avg_confidence(word_confs: list) -> float:
    """Average confidence across all words detected in an image."""
    if not word_confs:
        return 0.0
    return statistics.mean(w["confidence"] for w in word_confs)


def _format_eta(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s}s" if m else f"{s}s"


def run_pseudo_labeler(data_dir: str = DATA_DIR, output_csv: str = OUTPUT_CSV):
    data_path = Path(data_dir)

    print(f"\n{'='*60}")
    print(f"  Pseudo-Labeler  |  dir: {data_dir}")
    print(f"{'='*60}")

    # Gather all image files
    files = sorted(
        f for f in data_path.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
    )

    if not files:
        print("No images found in the data directory.")
        return

    # Resume support — skip already-processed files
    already_done = _load_existing_labels(output_csv)
    to_process   = [f for f in files if f.name not in already_done]

    print(f"  Total images   : {len(files)}")
    print(f"  Already labelled: {len(already_done)}")
    print(f"  To process     : {len(to_process)}")

    if not to_process:
        print("\nAll images already labelled. Nothing to do.")
        return

    # Stats counters
    n_readable  = 0
    n_low_conf  = 0
    n_error     = 0
    n_unreadable = 0

    # Open CSV in append mode so resuming doesn't overwrite prior rows
    write_header = not os.path.exists(output_csv) or os.path.getsize(output_csv) == 0

    start_time = time.time()

    with open(output_csv, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["file_name", "text", "avg_confidence", "needs_review"])

        for i, fpath in enumerate(to_process, start=1):
            # ── ETA calculation ───────────────────────────────────────────────
            elapsed   = time.time() - start_time
            rate      = elapsed / i
            remaining = rate * (len(to_process) - i)
            eta_str   = _format_eta(remaining) if i > 1 else "calculating..."

            print(f"  [{i:>4}/{len(to_process)}] {fpath.name:<40} ETA: {eta_str}", end="  ")

            try:
                image_bytes = fpath.read_bytes()
                result       = extract_prescription_text(image_bytes)

                if "error" in result:
                    raise RuntimeError(result["error"])

                cleaned_text = result.get("cleaned_text", "").strip()
                word_confs   = result.get("word_confidences", [])
                avg_conf     = round(_avg_confidence(word_confs), 3)

                if not cleaned_text:
                    cleaned_text = "UNREADABLE"
                    needs_review = "YES"
                    n_unreadable += 1
                    print("→ UNREADABLE")
                elif avg_conf < LOW_CONF_THRESHOLD:
                    needs_review = "YES"
                    n_low_conf  += 1
                    n_readable  += 1
                    print(f"→ LOW_CONF ({avg_conf:.2f})")
                else:
                    needs_review = "no"
                    n_readable  += 1
                    print(f"→ OK ({avg_conf:.2f})")

                writer.writerow([fpath.name, cleaned_text, avg_conf, needs_review])

            except Exception as e:
                print(f"→ ERROR: {e}")
                writer.writerow([fpath.name, "ERROR", 0.0, "YES"])
                n_error += 1

            # Flush after every row so progress is preserved if interrupted
            f.flush()

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  COMPLETE in {_format_eta(total_time)}")
    print(f"{'='*60}")
    print(f"  Readable (high conf) : {n_readable - n_low_conf}")
    print(f"  Low confidence flagged: {n_low_conf}  ← review these rows!")
    print(f"  Unreadable           : {n_unreadable}")
    print(f"  Errors               : {n_error}")
    print(f"  Output CSV           : {output_csv}")
    print(f"\n  ⚠  CRITICAL: Open labels.csv and manually correct all rows")
    print(f"     where needs_review='YES' before running train_custom_ocr.py\n")


if __name__ == "__main__":
    run_pseudo_labeler()
