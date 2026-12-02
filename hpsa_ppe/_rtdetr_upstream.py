"""Use official RT-DETR model modules with the repository's own data pipeline."""
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType


def load_model_packages():
    """Avoid upstream dataset and CLI initializers tied to old torchvision APIs."""
    source = Path("third_party/RT-DETR/rtdetr_pytorch/src").resolve()
    if not (source / "nn/backbone/presnet.py").is_file():
        raise ImportError("Install the pinned RT-DETR PyTorch source described in README.md.")
    packages = ("src", "src.core", "src.nn", "src.nn.backbone", "src.zoo", "src.zoo.rtdetr", "src.misc")
    for name in packages:
        path = str(source.joinpath(*name.split(".")[1:]))
        if name in sys.modules:
            if path not in getattr(sys.modules[name], "__path__", ()):
                raise ImportError(f"Another {name} package is already loaded.")
            continue
        module = ModuleType(name)
        module.__path__ = [path]
        module.__package__ = name
        sys.modules[name] = module
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, module)
    sys.modules["src.core"].register = import_module("src.core.yaml_utils").register
