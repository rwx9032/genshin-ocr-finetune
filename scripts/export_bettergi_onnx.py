#!/usr/bin/env python3
"""Export a Yap checkpoint and verify CPU ONNX inference."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yap.finetune import main

if __name__ == "__main__":
    sys.argv.insert(1, "export")
    main()
