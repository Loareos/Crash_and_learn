import json
import yaml
from PIL import Image


MAP_YAML = "maps/NomDeTaMap/NomDeTaMap_map.yaml"


with open(MAP_YAML) as f:
    meta = yaml.safe_load(f)

img = Image.open(MAP_YAML.replace(".yaml", ".png"))

info = {
    "resolution": float(meta["resolution"]),
    "origin_x": float(meta["origin"][0]),
    "origin_y": float(meta["origin"][1]),
    "width": img.width,
    "height": img.height,
    "image": MAP_YAML.replace(".yaml", ".png")
}

with open("web/map_info.json", "w") as f:
    json.dump(info, f, indent=4)