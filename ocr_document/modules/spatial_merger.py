from typing import Dict, List, Tuple
import numpy as np


def merge_text_spatially(
    printed_blocks: List[Dict],
    handwritten_blocks: List[Dict],
    line_y_tolerance_ratio: float = 0.60,
) -> Tuple[str, List[Dict]]:
    """
    Merges printed and handwritten text blocks in natural reading order
    (top-to-bottom line grouping, left-to-right within each line).
    """
    all_blocks = printed_blocks + handwritten_blocks
    if not all_blocks:
        return "", []

    heights = [max(1, b["bbox"][3] - b["bbox"][1]) for b in all_blocks]
    median_height = float(np.median(heights))
    y_tolerance = max(10.0, median_height * line_y_tolerance_ratio)

    # Sort initially by vertical center
    def y_center(block: Dict) -> float:
        return (block["bbox"][1] + block["bbox"][3]) / 2.0

    sorted_by_y = sorted(all_blocks, key=y_center)

    lines: List[List[Dict]] = []
    for block in sorted_by_y:
        cy = y_center(block)
        if not lines:
            lines.append([block])
            continue

        last_line_cy = float(np.mean([y_center(b) for b in lines[-1]]))
        if abs(cy - last_line_cy) <= y_tolerance:
            lines[-1].append(block)
        else:
            lines.append([block])

    ordered_blocks: List[Dict] = []
    line_strings: List[str] = []

    for line in lines:
        line_sorted = sorted(line, key=lambda b: b["bbox"][0])
        ordered_blocks.extend(line_sorted)
        line_strings.append(" ".join(b["text"] for b in line_sorted))

    merged_text = "\n".join(line_strings)
    return merged_text, ordered_blocks