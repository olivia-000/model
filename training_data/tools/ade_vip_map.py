"""ADE20K (150 classes, e.g. facebook/mask2former-swin-large-ade-semantic) -> ViPlanner class names.

viplanner_core only ships a COCO mapping (coco_sem_meta._COCO_MAPPING); this is the same idea for
ADE20K, user request 2026-11-03 (the COCO model called grass laid on stairs "stairs" in most frames).
ADE20K labels not listed here become "static" (an obstacle), like unmapped COCO classes.
"""

ADE_TO_VIP = {
    "floor": "floor", "rug": "floor",
    "stairs": "stairs", "stairway": "stairs", "step": "stairs", "escalator": "stairs",
    "sidewalk": "sidewalk", "path": "sidewalk",
    "road": "road", "runway": "road", "dirt track": "road",
    "grass": "terrain", "field": "terrain", "earth": "terrain", "land": "terrain", "hill": "terrain",
    "sand": "sand",
    "wall": "wall", "column": "wall",
    "fence": "fence", "railing": "fence", "bannister": "fence",
    "building": "building", "house": "building", "skyscraper": "building", "tower": "building", "hovel": "building",
    "sky": "sky",
    "tree": "vegetation", "plant": "vegetation", "flower": "vegetation", "palm": "vegetation",
    "mountain": "vegetation", "rock": "vegetation",
    "water": "water_surface", "sea": "water_surface", "river": "water_surface", "lake": "water_surface",
    "swimming pool": "water_surface", "waterfall": "water_surface",
    "ceiling": "ceiling",
    "door": "door", "screen door": "door",
    "person": "person",
    "car": "vehicle", "bus": "vehicle", "truck": "vehicle", "van": "vehicle", "airplane": "vehicle",
    "boat": "vehicle", "ship": "vehicle",
    "bicycle": "bicycle", "minibike": "motorcycle",
    "pole": "pole", "streetlight": "pole",
    "traffic light": "traffic_light", "signboard": "traffic_sign",
    "bench": "bench", "bridge": "bridge",
    "cabinet": "furniture", "table": "furniture", "chair": "furniture", "sofa": "furniture", "shelf": "furniture",
    "armchair": "furniture", "seat": "furniture", "desk": "furniture", "wardrobe": "furniture",
    "chest of drawers": "furniture", "counter": "furniture", "bookcase": "furniture", "coffee table": "furniture",
    "kitchen island": "furniture", "swivel chair": "furniture", "stool": "furniture", "bed": "furniture",
}


def build_ade_table(id2label):
    """model class id -> ViPlanner class name."""
    return {int(i): ADE_TO_VIP.get(name.strip(), "static") for i, name in id2label.items()}
