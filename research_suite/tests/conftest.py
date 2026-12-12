import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(RESEARCH_ROOT) not in sys.path:
    sys.path.append(str(RESEARCH_ROOT))

import torch
torch.set_num_threads(1)