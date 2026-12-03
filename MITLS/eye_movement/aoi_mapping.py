"""Classify ACT-R visual target coordinates for MITLS eye-movement analysis."""

AOI_BOXES = {
    "TARS": ((0, 865, 800, 1374),),
    "PFD": ((1041, 636, 1532, 963),),
    "E_W_CAS": ((1592, 681, 1674, 1038),),
    "ND": ((1719, 682, 2126, 1036),),
    "Central_Console": ((1724, 1233, 2282, 1374),),
    "Outside_Window": ((0, 0, 2555, 344), (0, 0, 924, 852)),
}

# Discrete ACT-R targets that are associated with an AoI independently of
# its rectangle. Keep neighboring controls under the normal box rules.
TARGET_AOIS = {
    (1820, 1400): "ND",  # YAW_TRIM
    (1700, 990): "ND",  # RUDD_TRIM
    (1690, 1010): "ND",  # FLAPS_POS
    (1120, 370): "Outside_Window",  # BIRDS
    (1120, 440): "Outside_Window",  # RUNWAY_NUMBER
    (1120, 340): "Outside_Window",  # RUNWAY_CENTERLINE_DEVIATION
}


def classify_fixation_to_aoi(x: int, y: int) -> str:
    target = TARGET_AOIS.get((x, y))
    if target is not None:
        return target
    for name, boxes in AOI_BOXES.items():
        if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes):
            return name
    return "Other"
