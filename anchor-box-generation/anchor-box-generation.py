import math

def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    stride = image_size / feature_size
    anchors: list[list[float]] = []
    
    wh_pairs: list[tuple[float, float]] = []
    for s in scales:
        for r in aspect_ratios:
          sqrt_r = math.sqrt(r)
          w = s * sqrt_r
          h = s / sqrt_r
          wh_pairs.append((w, h))
        
    for i in range(feature_size):
        cy = (i + 0.5) * stride
        for j in range(feature_size):
              cx = (j + 0.5) * stride
            
              for w, h in wh_pairs:
                x1 = cx - w / 2.0
                y1 = cy - h / 2.0
                x2 = cx + w / 2.0
                y2 = cy + h / 2.0
                anchors.append([float(x1), float(y1), float(x2), float(y2)])
    
    return anchors