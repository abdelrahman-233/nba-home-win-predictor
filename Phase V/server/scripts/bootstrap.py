"""Build the database and the initial model without starting the server."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')

from app import service  # noqa: E402

if __name__ == '__main__':
    service.bootstrap()
    card = service.model_card()
    print(json.dumps({k: card[k] for k in ('active', 'current_season')}, indent=2, default=str))
