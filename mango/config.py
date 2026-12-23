"""Everything that differs between one home and the next. Set these as environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).parent
OWNER = os.environ.get("MANGO_OWNER", "Boss")  # the one person he takes orders from
DATA = Path(os.environ.get("MANGO_HOME", Path.home() / ".mango"))  # memory, models and made audio
MODELS = DATA / "models"
MIC = os.environ.get("MANGO_MIC", "")  # part of a microphone's name; empty uses the default
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/chat"
CLAUDE_KEY = os.environ.get("ANTHROPIC_API_KEY")  # optional
