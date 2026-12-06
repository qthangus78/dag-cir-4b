"""Self-Contained End-to-End Verification & Demo Gallery Generator.

Creates a realistic mini multi-modal CIR benchmark (complete with single-image queries,
multi-image queries, question-format paraphrases, and explicit hard negatives),
runs the full `AutonomousCIRPipeline`, verifies the `<= 4B` parameter audit,
computes retrieval metrics, and exports a sample public-test ZIP marked
`DEMO_DO_NOT_SUBMIT`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pinpoint_dataset import PinPointEvalDataset
from src.evaluation.metrics import evaluate_predictions, format_metrics_markdown
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from src.submission.codabench_exporter import export_codabench_submission


def _draw_gallery_item(
    path: Path,
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int],
    stripe_mode: str = "none",
    shape: str = "square",
    stripe_rgb: tuple[int, int, int] = (20, 20, 20),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (192, 192), bg_rgb)
    draw = ImageDraw.Draw(im)

    if shape == "circle":
        draw.ellipse((28, 28, 164, 164), fill=fg_rgb)
    else:
        draw.rounded_rectangle((28, 28, 164, 164), radius=14, fill=fg_rgb)

    if stripe_mode == "vertical":
        for x in range(38, 156, 16):
            draw.rectangle((x, 32, x + 6, 160), fill=stripe_rgb)
    elif stripe_mode == "horizontal":
        for y in range(38, 156, 16):
            draw.rectangle((32, y, 160, y + 6), fill=stripe_rgb)

    im.save(path)


def generate_demo_dataset(base_dir: Path) -> Path:
    img_dir = base_dir / "images"
    specs = [
        # ID, Title, FG color, Stripe, Shape, Stripe Color
        ("img_white_plain", "White Minimalist Pillow", (245, 245, 245), "none", "square", (20, 20, 20)),
        ("img_white_vblack_1", "White Pillow w/ Black Vertical Stripes", (245, 245, 245), "vertical", "square", (18, 18, 18)),
        ("img_white_vblack_2", "Cream Pillow w/ Dark Vertical Stripes", (236, 236, 230), "vertical", "square", (28, 28, 28)),
        ("img_white_hblack", "White Pillow w/ Black Horizontal Stripes", (245, 245, 245), "horizontal", "square", (18, 18, 18)),
        ("img_solid_black", "Solid Black Pillow (Hard Negative)", (22, 22, 25), "none", "square", (22, 22, 25)),
        ("img_red_plain", "Crimson Red Cushion", (215, 38, 45), "none", "square", (20, 20, 20)),
        ("img_red_vwhite", "Red Cushion w/ White Vertical Stripes", (215, 38, 45), "vertical", "square", (245, 245, 245)),
        ("img_blue_plain", "Royal Blue Dress/Top", (35, 85, 215), "none", "square", (245, 245, 245)),
        ("img_blue_hwhite", "Blue Top w/ White Horizontal Stripes", (35, 85, 215), "horizontal", "square", (245, 245, 245)),
        ("img_green_circle", "Emerald Green Round Pouf", (35, 165, 75), "none", "circle", (20, 20, 20)),
        ("img_yellow_plain", "Mustard Yellow Pillow", (235, 195, 35), "none", "square", (20, 20, 20)),
        ("img_purple_vwhite", "Lavender Cushion w/ Vertical Stripes", (150, 70, 195), "vertical", "square", (245, 245, 245)),
        ("img_pink_plain", "Blush Pink Cushion", (235, 110, 165), "none", "square", (20, 20, 20)),
        ("img_orange_circle", "Terracotta Round Pouf", (230, 115, 40), "none", "circle", (20, 20, 20)),
        ("img_brown_plain", "Warm Tan Leather Cushion", (145, 95, 55), "none", "square", (20, 20, 20)),
        ("img_green_vwhite", "Olive Cushion w/ Vertical Stripes", (55, 150, 75), "vertical", "square", (245, 245, 245)),
        ("img_yellow_hblack", "Gold Pillow w/ Horizontal Stripes", (235, 195, 35), "horizontal", "square", (25, 25, 25)),
        ("img_pink_circle", "Rose Velvet Round Pouf", (225, 95, 155), "none", "circle", (20, 20, 20)),
        ("img_purple_plain", "Deep Violet Minimalist Pillow", (125, 55, 185), "none", "square", (20, 20, 20)),
        ("img_orange_vwhite", "Coral Cushion w/ Vertical Stripes", (235, 110, 55), "vertical", "square", (245, 245, 245)),
        ("img_teal_circle", "Teal Round Pouf", (35, 165, 175), "none", "circle", (20, 20, 20)),
        ("img_beige_plain", "Sand Beige Linen Pillow", (210, 190, 155), "none", "square", (20, 20, 20)),
    ]

    corpus = []
    for iid, title, fg, st, shp, s_rgb in specs:
        p = img_dir / f"{iid}.png"
        _draw_gallery_item(p, (228, 232, 238), fg, stripe_mode=st, shape=shp, stripe_rgb=s_rgb)
        corpus.append(
            {
                "image_id": iid,
                "image_path": f"images/{iid}.png",
                "title": title,
                "category": "Home & Fashion Demo",
            }
        )

    queries = [
        # Base Query 1 (PinPoint pillow example!) + Question Paraphrase
        {
            "query_id": "q1_imperative",
            "base_query_id": "base_pillow_stripes",
            "reference_ids": ["img_white_plain"],
            "modification_text": "Add black vertical stripes",
            "positive_ids": ["img_white_vblack_1", "img_white_vblack_2"],
            "hard_negative_ids": ["img_solid_black", "img_white_hblack"],
            "domain": "Home Decor",
        },
        {
            "query_id": "q1_question_paraphrase",
            "base_query_id": "base_pillow_stripes",
            "reference_ids": ["img_white_plain"],
            "modification_text": "Can you put black vertical stripes on this?",
            "positive_ids": ["img_white_vblack_1", "img_white_vblack_2"],
            "hard_negative_ids": ["img_solid_black", "img_white_hblack"],
            "domain": "Home Decor",
        },
        # Query 2: Negation / Removal ("without stripes")
        {
            "query_id": "q2_negation",
            "base_query_id": "base_remove_stripes",
            "reference_ids": ["img_blue_hwhite"],
            "modification_text": "Find me this blue item without stripes, make it solid plain blue",
            "positive_ids": ["img_blue_plain"],
            "hard_negative_ids": ["img_white_vblack_1"],
            "domain": "Fashion",
        },
        # Query 3: Multi-Image Composition Query (13.4% of PinPoint!)
        {
            "query_id": "q3_multi_image",
            "base_query_id": "base_multi_red_stripes",
            "reference_ids": ["img_red_plain", "img_white_vblack_1"],
            "modification_text": "Combine the red color with white vertical stripes",
            "positive_ids": ["img_red_vwhite"],
            "hard_negative_ids": ["img_solid_black", "img_blue_plain"],
            "domain": "Home Decor",
        },
    ]

    (base_dir / "corpus.json").write_text(
        json.dumps(corpus, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (base_dir / "queries.json").write_text(
        json.dumps(queries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return base_dir


def main() -> None:
    demo_dir = ROOT / "data" / "demo_benchmark"
    out_dir = ROOT / "outputs" / "demo_verification"
    index_dir = out_dir / "index"

    generate_demo_dataset(demo_dir)
    ds = PinPointEvalDataset(demo_dir, for_training=False)

    pipeline = AutonomousCIRPipeline(ROOT / "configs" / "default_4b_pipeline.yaml")
    print("=== [1/4] Parameter Budget & Open-License Audit (<= 4B Limit) ===")
    print(pipeline.auditor.to_markdown_table())

    print("\n=== [2/4] Offline Gallery Indexing ===")
    idx_stats = pipeline.build_gallery_index(ds.corpus, save_dir=index_dir)
    print(json.dumps(idx_stats, indent=2))

    print("\n=== [3/4] Autonomous Retrieval & Evaluation ===")
    predictions, diagnostics = pipeline.retrieve_batch(ds.queries, top_k=10)
    for q, pred in zip(ds.queries, predictions):
        print(
            f"  Query [{q.query_id}] (refs={q.reference_ids}, '{q.modification_text}')\n"
            f"    -> Top-3: {pred.ranked_image_ids[:3]} | Reranked={pred.reranked_count} | "
            f"Latency={pred.latency_ms:.2f} ms"
        )

    metrics = evaluate_predictions(predictions, ds.qrels)
    print("\n" + format_metrics_markdown(metrics))

    print("\n=== [4/4] Codabench Format Smoke Check ===")
    exported = export_codabench_submission(
        predictions=predictions,
        output_dir=out_dir,
        expected_query_ids=[q.query_id for q in ds.queries],
        do_not_submit="DEMO",
    )
    diagnostics["evaluation_metrics"] = metrics
    (out_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Verified demo ZIP (do not submit): {exported['zip']}")


if __name__ == "__main__":
    main()
