"""Fixed SH17-to-CPPE training schedule and shared configuration."""
from hpsa_ppe._records import inner
from hpsa_ppe._yolo import schedule
from hpsa_ppe.data import config

STEPS = 2640
LR, ETA_MIN = 1e-4, 1e-5
SEEDS = (42, 43, 44)


def cfg_for(seed):
    return dict(config(), epochs=30, seed=seed)


def sequence(seed):
    source, target = schedule(cfg_for(seed), 6479, 700)
    if len(source) != STEPS or len(target) != STEPS:
        raise ValueError("Unexpected CPPE training schedule")
    digest = inner(source, target)
    return {"seed": seed, "source": source, "target": target, "sha256": digest}, {"internal": digest}
