"""ShopNest support agent: answers policy questions, looks up orders, opens refunds."""

import os

__version__ = "0.1.0"

# Here, because ONNX Runtime reads it when it is first imported.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
