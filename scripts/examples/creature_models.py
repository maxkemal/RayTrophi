"""Studio Python workspace. Inspect the model cache without changing the scene."""
import rt

for row in rt.fauna.status()["models"]:
    print(row["kind"], row["id"], row["model"], row["lod_triangles"],
          row["memory_bytes"], row["cache"], row["gpu_bytes"], row["error"])
    if "female" in row:
        print("  female", row["female"]["model"], row["female"]["gpu_bytes"])
