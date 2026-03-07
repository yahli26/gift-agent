"""
Convert a Google Sheets export to the canonical gifts.csv format.

The Google Sheets CSV has columns:
    title, price, audience, relationship, image_url, url, description

The canonical gifts.csv format:
    id, title, description, price, category, audience, relationship, url, image_url

This script:
  1. Strips '$' from prices
  2. Infers a 'category' from title + description keywords
  3. Assigns sequential IDs
  4. Reorders columns to match the canonical format

Usage:
    python -m src.data.prepare_csv <input_csv> [--output data/gifts.csv] [--append]
"""

import argparse
import csv
import re
import sys
import os

# ── Category inference rules ────────────────────────────────────────
# Each tuple: (category_name, [keywords that trigger it])
# Checked top-to-bottom; first match wins.
CATEGORY_RULES: list[tuple[str, list[str]]] = [
    ("Electronics",   ["headphones", "keyboard", "smart mug", "laser pointer",
                       "sound machine", "bone conduction", "arc lighter"]),
    ("Gaming",        ["gaming keyboard", "nintendo", "console"]),
    ("Kitchen",       ["coffee", "espresso", "moka", "pasta", "charcuterie",
                       "bartender", "coaster", "matcha", "dispenser", "mug",
                       "apron", "aeropress"]),
    ("Home & Garden", ["hydroponic", "herb", "propagation", "bookend",
                       "incense", "candle", "night light", "globe",
                       "scratch-off map", "scratch off", "cork globe",
                       "frankincense"]),
    ("Fitness",       ["yoga", "pilates", "mat", "running belt", "armband",
                       "balance board", "protective shorts", "fitletic"]),
    ("Outdoors",      ["hammock", "camping", "blanket", "parachute", "lighter",
                       "sand-free"]),
    ("Art & Crafts",  ["easel", "painting", "watercolor", "clay", "crochet",
                       "woobles"]),
    ("Beauty",        ["jade roller", "gua sha", "skincare", "balm",
                       "shower steamer", "scalp massager", "tallow",
                       "beef tallow"]),
    ("Books",         ["book", "manifest", "what happened"]),
    ("Toys & Games",  ["card game", "board game", "meme", "burrito",
                       "chameleon", "chess", "shot glass"]),
    ("Drinkware",     ["water bottle", "tumbler", "beer stein", "owala",
                       "stanley"]),
    ("Gifts",         ["date night", "scratch off date", "sunflower",
                       "pocket sunflower"]),
]


def infer_category(title: str, description: str) -> str:
    """Best-effort category inference from title + description keywords."""
    combined = f"{title} {description}".lower()
    for category, keywords in CATEGORY_RULES:
        if any(kw in combined for kw in keywords):
            return category
    return "General"


def clean_price(price_str: str) -> float:
    """Remove '$', commas, whitespace → float."""
    cleaned = re.sub(r"[^\d.]", "", str(price_str))
    return round(float(cleaned), 2) if cleaned else 0.0


def convert_csv(input_path: str, output_path: str, append: bool = False):
    """Read the Google Sheets export and write canonical gifts.csv format."""

    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print("❌ No rows found in input file.")
        return

    # ── Determine starting ID ──────────────────────────────────────
    start_id = 1
    existing_titles: set[str] = set()

    if append and os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
            if existing:
                start_id = max(int(r["id"]) for r in existing) + 1
                existing_titles = {r["title"].strip() for r in existing}
        print(f"📎 Append mode — starting ID: {start_id}, existing products: {len(existing_titles)}")

    # ── Transform rows ─────────────────────────────────────────────
    output_rows = []
    skipped = 0
    for i, row in enumerate(rows):
        title = row.get("title", "").strip().strip('"')

        # Skip duplicates when appending
        if append and title in existing_titles:
            skipped += 1
            continue

        price = clean_price(row.get("price", "0"))
        audience = row.get("audience", "unisex").strip().lower()
        relationship = row.get("relationship", "any").strip().lower()
        image_url = row.get("image_url", "").strip()
        url = row.get("url", "").strip()
        description = row.get("description", "").strip().strip('"')
        category = infer_category(title, description)

        output_rows.append({
            "id": start_id + len(output_rows),
            "title": title,
            "description": description,
            "price": price,
            "category": category,
            "audience": audience,
            "relationship": relationship,
            "url": url,
            "image_url": image_url,
        })

    if skipped:
        print(f"   ⏭️  Skipped {skipped} duplicate titles.")

    if not output_rows:
        print("✅ Nothing new to write.")
        return

    # ── Write output ───────────────────────────────────────────────
    fieldnames = ["id", "title", "description", "price", "category",
                  "audience", "relationship", "url", "image_url"]

    mode = "a" if append else "w"
    write_header = not append or not os.path.exists(output_path)

    # Ensure existing file ends with a newline before appending
    if append and os.path.exists(output_path):
        with open(output_path, "rb") as f:
            f.seek(-1, 2)  # seek to last byte
            if f.read(1) != b"\n":
                with open(output_path, "a", encoding="utf-8") as fix:
                    fix.write("\n")

    with open(output_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(output_rows)

    print(f"✅ Wrote {len(output_rows)} products to {output_path}")
    print(f"   IDs: {output_rows[0]['id']} → {output_rows[-1]['id']}")
    categories = sorted(set(r["category"] for r in output_rows))
    print(f"   Categories: {categories}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert Google Sheets CSV export → canonical gifts.csv format"
    )
    parser.add_argument("input", help="Path to the Google Sheets CSV export")
    parser.add_argument("--output", default="data/production_data.csv",
                        help="Output path (default: data/production_data.csv)")
    parser.add_argument("--append", action="store_true",
                        help="Append to existing CSV instead of overwriting")
    args = parser.parse_args()

    convert_csv(args.input, args.output, args.append)
