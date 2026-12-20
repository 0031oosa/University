"""Откат модели: переносит алиас champion на предыдущую версию (previous-champion или указанную).

python scripts/rollback.py                # на previous-champion
python scripts/rollback.py --version 1    # на конкретную версию
После отката: POST /admin/reload (режим registry) или выкатка образа с нужной версией.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.config import load_params  # noqa: E402
from churn.tracking import get_alias_version, setup  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--version", default=None)
a = ap.parse_args()
p = load_params()
client = setup(p)
name = p["mlflow"]["registered_model"]
cur = get_alias_version(client, name, "champion")
target = a.version or get_alias_version(client, name, "previous-champion").version
client.set_registered_model_alias(name, "champion", str(target))
print(f"champion: v{cur.version} -> v{target}")
