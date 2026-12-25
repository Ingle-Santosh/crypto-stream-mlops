"""Guard against services importing packages their container images do not install."""

import subprocess
import sys

BLOCKER = """
import sys

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {blocked!r}:
            raise ModuleNotFoundError(name)

sys.meta_path.insert(0, Blocker())
import {module}
"""


def _import_without(module: str, blocked: set[str]) -> subprocess.CompletedProcess:
    code = BLOCKER.format(blocked=blocked, module=module)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_inference_imports_without_training_dependencies():
    result = _import_without("inference.src.main", {"mlflow", "duckdb", "confluent_kafka"})
    assert result.returncode == 0, result.stderr
