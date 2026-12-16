#!/usr/bin/env python
"""Build docs/dengue/ (visual report) from dengue_ewarn outputs.

  python scripts/build_site.py                                   # tag dengue（台南 + 高雄）
  python scripts/build_site.py --tag dengue_all --panel dengue_all  # 第三輪：全台 274 鄉鎮
  FT_LANG=en python scripts/build_site.py [--figures]               # 英文版 docs/en/dengue/：讀已發布的 docs/dengue/data.json；--figures 重畫圖（需回測 parquet）
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dengue_ewarn import SITE_DIR  # noqa: E402
from dengue_ewarn.site import build, build_en  # noqa: E402
from forecast_teller.i18n import EN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="dengue"); ap.add_argument("--panel", default=None)
ap.add_argument("--site-dir", default=None, help="override output dir (default docs/dengue)")
ap.add_argument("--figures", action="store_true", help="FT_LANG=en only: redraw the English figures")
args = ap.parse_args()
if EN:
    d = build_en(panel=args.panel, figures=args.figures)
    print(f"site → docs/en/dengue | from docs/dengue/data.json ({d['generated_at']})"); sys.exit()
d = build(tag=args.tag, panel=args.panel, site_dir=args.site_dir)
print(f"site → {args.site_dir or SITE_DIR} | figures: {[c['figure'] for c in d['cases']] + [d['illustration']['figure']]} | AUC asof_adj tfm {d['auc']['asof_adj']['tfm']} | scope {d['scope_text']}")
