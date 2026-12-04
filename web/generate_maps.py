import os
import json
import yaml

maps = []

for name in os.listdir("maps"):

    folder = os.path.join("maps", name)

    if not os.path.isdir(folder):
        continue

    yaml_path = os.path.join(
        folder,
        f"{name}_map.yaml"
    )

    if not os.path.exists(yaml_path):
        continue

    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    maps.append({
        "name": name,
        "image": f"/maps/{name}/{name}_map.png",
        "resolution": cfg["resolution"],
        "origin_x": cfg["origin"][0],
        "origin_y": cfg["origin"][1]
    })

with open("web/map_info.json", "w") as f:
    json.dump(
        maps,
        f,
        indent=4
    )

print("web/map_info.json generated")