import os
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import argparse
import glob
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch

import config
from modules.preprocessor import SUPPORTED_EXTS, load_document_pages
from modules.detector import HandwritingDetector
from modules.htr_trocr import HandwritingRecognizer
from modules.ocr_paddle import PrintedTextRecognizer
from modules.spatial_merger import merge_text_spatially
from modules.early_exit import run_early_exit
from modules.multimodal_clf import MultimodalClassifierWrapper


def parse_mock_boxes(box_args: Optional[List[str]]) -> Optional[List[Tuple[int, int, int, int]]]:
    if not box_args:
        return None
    parsed = []
    for item in box_args:
        coords = [int(x.strip()) for x in item.split(",")]
        if len(coords) != 4:
            raise ValueError(f"Invalid mock box format '{item}'. Expected x1,y1,x2,y2.")
        parsed.append(tuple(coords))
    return parsed


def resolve_input_files(input_arg: str, limit: Optional[int] = None) -> List[Path]:
    """
    Resolves a single file path, a directory (searched recursively), or a glob pattern
    into a sorted list of supported document files.
    """
    files: List[Path] = []

    if any(ch in input_arg for ch in ("*", "?", "[")):
        matches = [Path(p) for p in glob.glob(input_arg, recursive=True)]
        for p in matches:
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                files.append(p)
            elif p.is_dir():
                files.extend(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS)
    else:
        path = Path(input_arg)
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {input_arg}")
        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = [f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]

    # Deduplicate and sort for deterministic ordering
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No supported document files found for input: {input_arg}")

    if limit is not None and limit > 0:
        files = files[:limit]

    return files


def export_txt(output_path: Path, doc_name: str, page_results: List[Dict]) -> None:
    lines = [f"DOCUMENT REPORT: {doc_name}", "=" * 70]
    for res in page_results:
        lines.append(f"\n--- PAGE {res['page_index']} ---")
        lines.append(f"Predicted Class : {res['classification']['predicted_class']}")
        lines.append(f"Confidence      : {res['classification']['confidence']:.4f}")
        lines.append(f"Method          : {res['classification']['method']}")
        if res["low_confidence_warning"]:
            lines.append("WARNING         : Low confidence classification (< threshold)")

        lines.append("\n[HANDWRITTEN TEXT (TrOCR)]")
        if res["handwritten_blocks"]:
            for b in res["handwritten_blocks"]:
                lines.append(f"  - {b['text']}  (bbox={b['bbox']})")
        else:
            lines.append("  (None)")

        lines.append("\n[PRINTED TEXT (PaddleOCR)]")
        if res["printed_blocks"]:
            for b in res["printed_blocks"]:
                lines.append(f"  - {b['text']}  (bbox={b['bbox']}, conf={b['confidence']:.2f})")
        else:
            lines.append("  (None)")

        lines.append("\n[SPATIALLY MERGED TEXT]")
        lines.append(res["merged_text"] if res["merged_text"] else "(Empty)")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal Document Classification & OCR Baseline Pipeline")
    parser.add_argument("--input", required=True, help="Path to a file, directory, or glob pattern.")
    parser.add_argument("--limit", type=int, default=5, help="Max number of files to process in batch mode (0 = all).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    parser.add_argument("--no-early-exit", action="store_true", help="Force full ResNet-18 + BERTurk fusion execution.")
    parser.add_argument("--force-untrained-yolo", action="store_true", help="Use raw COCO YOLO detections as masks.")
    parser.add_argument(
        "--mock-box",
        action="append",
        help="Optional manual handwriting bbox 'x1,y1,x2,y2' to test cropping, masking, and TrOCR mechanically.",
    )
    parser.add_argument("--clf-weights", default=config.FUSION_WEIGHTS_PATH, help="Optional path to trained fusion head checkpoint (.pt).")
    args = parser.parse_args()

    mock_boxes = parse_mock_boxes(args.mock_box)
    input_files = resolve_input_files(args.input, limit=args.limit)
    print(f"[INFO] Found {len(input_files)} file(s) to process.")
    print(f"[INFO] Initializing pipeline on device: {args.device}")

    t_init = time.perf_counter()
    detector = HandwritingDetector(config.YOLO_MODEL_PATH, device=args.device, conf_threshold=config.YOLO_CONF_THRESHOLD)
    htr = HandwritingRecognizer(config.TROCR_MODEL_NAME, device=args.device)
    ocr = PrintedTextRecognizer(lang="tr", device=args.device)
    classifier = MultimodalClassifierWrapper(
        config.BERTURK_MODEL_NAME,
        config.CLASSES,
        device=args.device,
        weights_path=args.clf_weights,
    )
    print(f"[INFO] All models loaded in {(time.perf_counter() - t_init):.2f} s\n")

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for file_idx, file_path in enumerate(input_files, start=1):
        print("\n" + "#" * 70)
        print(f"FILE [{file_idx}/{len(input_files)}]: {file_path}")
        print("#" * 70)

        t_prep = time.perf_counter()
        try:
            pages = load_document_pages(str(file_path), max_long_side=config.MAX_IMAGE_LONG_SIDE)
        except Exception as exc:
            print(f"[ERROR] Skipping '{file_path.name}': {exc}")
            continue
        prep_ms = (time.perf_counter() - t_prep) * 1000.0
        print(f"[INFO] Loaded {len(pages)} page(s) in {prep_ms:.1f} ms")

        page_results: List[Dict] = []

        for idx, page_rgb in enumerate(pages, start=1):
            print(f"\n--- PAGE {idx}/{len(pages)} (shape={page_rgb.shape}) ---")
            timings_ms: Dict[str, float] = {}

            # Stage 1: YOLOv11 Handwriting Detection & Masking
            t0 = time.perf_counter()
            det_out = detector.detect_and_mask(
                page_rgb,
                mock_boxes=mock_boxes,
                force_untrained_yolo=args.force_untrained_yolo,
            )
            timings_ms["yolo_detect_mask"] = (time.perf_counter() - t0) * 1000.0
            if det_out["used_untrained_bypass"]:
                print("[WARN] Pretrained YOLO11 has no 'handwriting' class; bypassing mask (0 crops).")

            # Stage 2: TrOCR Handwriting Recognition
            t0 = time.perf_counter()
            handwritten_blocks = htr.recognize_crops(det_out["crops"])
            timings_ms["trocr_htr"] = (time.perf_counter() - t0) * 1000.0

            # Stage 3: PaddleOCR Printed Text Recognition
            t0 = time.perf_counter()
            printed_blocks = ocr.recognize(det_out["masked_image"])
            timings_ms["paddle_ocr"] = (time.perf_counter() - t0) * 1000.0

            # Stage 4: Spatial Text Merging
            t0 = time.perf_counter()
            merged_text, ordered_blocks = merge_text_spatially(
                printed_blocks,
                handwritten_blocks,
                line_y_tolerance_ratio=config.LINE_Y_TOLERANCE_RATIO,
            )
            timings_ms["spatial_merge"] = (time.perf_counter() - t0) * 1000.0

            # Stage 5: Early Exit (Regex) or Multimodal Fusion
            t0 = time.perf_counter()
            clf_result = None if args.no_early_exit else run_early_exit(merged_text)
            if clf_result is not None:
                timings_ms["early_exit"] = (time.perf_counter() - t0) * 1000.0
                timings_ms["multimodal_fusion"] = 0.0
            else:
                timings_ms["early_exit"] = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                clf_result = classifier.predict(page_rgb, merged_text)
                timings_ms["multimodal_fusion"] = (time.perf_counter() - t1) * 1000.0

            total_ms = sum(timings_ms.values())
            low_conf = clf_result["method"] != "rule_match_ratio" and clf_result["confidence"] < config.LOW_CONFIDENCE_THRESHOLD

            print(f"Predicted Class  : {clf_result['predicted_class']} (conf={clf_result['confidence']:.4f}, method={clf_result['method']})")
            if low_conf:
                print("[WARN] Low confidence classification detected.")
            print(f"Class Probs      : {clf_result.get('probabilities', '-')}")
            print(f"Blocks Extracted : {len(printed_blocks)} printed, {len(handwritten_blocks)} handwritten")
            print("Stage Latencies  : " + ", ".join(f"{k}={v:.1f}ms" for k, v in timings_ms.items()))
            print(f"Total Page Time  : {total_ms:.1f} ms")

            preview = merged_text[:300].replace("\n", " | ")
            print(f"Merged Preview   : {preview}{'...' if len(merged_text) > 300 else ''}")

            page_results.append({
                "page_index": idx,
                "classification": clf_result,
                "low_confidence_warning": low_conf,
                "printed_blocks": printed_blocks,
                "handwritten_blocks": handwritten_blocks,
                "merged_text": merged_text,
                "ordered_blocks": ordered_blocks,
                "timings_ms": timings_ms,
            })

        out_txt = config.OUTPUT_DIR / f"{file_path.parent.name}_{file_path.stem}_result.txt"
        export_txt(out_txt, file_path.name, page_results)
        print(f"[INFO] Report exported to: {out_txt.resolve()}")

    if args.device == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"\n[PERF] Peak PyTorch VRAM allocated: {peak_vram_mb:.1f} MB")


if __name__ == "__main__":
    main()