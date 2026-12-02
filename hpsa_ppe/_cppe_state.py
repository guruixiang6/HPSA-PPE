"""Runtime paths shared by CPPE candidate generation and adaptation."""
from pathlib import Path
from hpsa_ppe import _cppe as formal
from hpsa_ppe._records import read, sha, store

ROOT = Path("outputs/cppe_sahi")
V6 = Path("outputs/sar")
V7 = Path("outputs/refresh")
