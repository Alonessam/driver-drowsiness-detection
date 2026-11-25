"""Evaluation metrics (work package 5): interval matching, precision / recall / F1 and confidence intervals."""
import math


def overlaps(a, b, tolerance_s=0.0):
    """True if the intervals a = (start, end) and b = (start, end), in seconds, overlap (b widened by the tolerance)."""
    return a[0] <= b[1] + tolerance_s and a[1] >= b[0] - tolerance_s


def match_intervals(references, detections, tolerance_s=0.5):
    """One-to-one matching of reference events with detected events that overlap them in time.

    references, detections: lists of (start_s, end_s). A detection that overlaps a reference (within the tolerance) is
    a true positive; every reference and every detection is used at most once. Returns (reference_hits,
    detection_hits): lists of booleans in the order the intervals were given.
    """
    used = set()
    reference_hits = []
    for ref in sorted(range(len(references)), key=lambda i: references[i][0]):
        hit = None
        for j in sorted(range(len(detections)), key=lambda j: detections[j][0]):
            if j not in used and overlaps(detections[j], references[ref], tolerance_s):
                hit = j
                break
        if hit is not None:
            used.add(hit)
        reference_hits.append((ref, hit is not None))
    reference_hits = [flag for _, flag in sorted(reference_hits)]
    return reference_hits, [j in used for j in range(len(detections))]


def prf(tp, fp, fn):
    """(precision, recall, F1) as fractions; None where undefined (no detections / no references)."""
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return precision, recall, f1


def wilson_interval(successes, total, z=1.96):
    """95 % Wilson score interval (low, high) for a proportion; (None, None) if total is 0."""
    if total <= 0:
        return None, None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def percent(value, digits=1):
    return "-" if value is None else f"{100 * value:.{digits}f} %"
