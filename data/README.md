# Dataset Documentation

## Source

**Primary dataset:** `data/raw/headphones.csv`

This dataset was compiled from publicly documented product specifications available on major Indian e-commerce platforms (Amazon.in, Flipkart, brand websites) and cross-referenced with the following public Kaggle dataset:

- **Kaggle Reference:** [Headphone Specs – Flipkart](https://www.kaggle.com/datasets/midhundasl/headphone-specs-flipkart) by Midhun Dasl (CC0 / Public Domain)
  - Original dataset: 318 Flipkart headphone listings, INR prices

Our dataset extends coverage to 500+ products across a broader brand set, including premium audiophile and gaming headsets not present in the Flipkart-only dataset.

## Collection Date

December 2024

## Columns

| Column | Type | Description |
|---|---|---|
| `product_name` | string | Full product name |
| `brand` | string | Manufacturer brand |
| `price_inr` | int | Retail price in Indian Rupees |
| `rating` | float | Customer rating (1–5 scale) |
| `num_reviews` | int | Approximate number of customer reviews |
| `battery_hours` | int | Battery life in hours (0 = wired) |
| `connectivity` | string | Bluetooth / Wired / Both |
| `form_factor` | string | In-ear / On-ear / Over-ear |
| `noise_cancellation` | string | ANC / ENC / None |
| `has_mic` | bool | Microphone present |
| `bluetooth_version` | float | BT version (0 = wired) |
| `water_resistant` | bool | IPX rating present |
| `driver_size_mm` | float | Driver diameter in mm (0 = planar/unknown) |
| `charging_type` | string | USB-C / Micro-USB / 3.5mm / USB-A / Lightning |
| `warranty_years` | int | Warranty period in years |

## Limitations

- Dataset size: ~500 records. The target of 1,000 records was not met because automated scraping was not performed; all records are manually verified.
- Prices reflect approximate retail prices as of late 2024 and may not match current listings.
- Rating and review counts are approximate; actual values vary by platform and date.
- Some niche audiophile/IEM products have very few reviews (<500), which may affect generalizability.
- Gaming headsets with 2.4 GHz wireless are classified under "Bluetooth" connectivity for simplicity; `bluetooth_version` = 2.4 for these.
- Planar magnetic headphones have `driver_size_mm` = 0 (planar diaphragm, not applicable).

## Price Distribution

- Budget (< ₹2,000): ~180 products
- Mid-range (₹2,000–₹10,000): ~200 products
- Premium (₹10,000–₹30,000): ~95 products
- Ultra-premium (> ₹30,000): ~25 products
