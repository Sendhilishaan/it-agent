"""Central configuration: model ids, thresholds, and the category taxonomy.

Everything tunable lives here so the graph, data generator, and eval harness all
agree on the same knobs. Env vars override the defaults (see ``.env.example``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


# The router, subagents, and data generator all read this taxonomy.
# "general" is the fallback / ambiguous bucket.
CATEGORIES: list[str] = [
    "account_access",
    "network",
    "hardware",
    "software",
    "general",
]

CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "account_access": "Login problems, password resets, MFA/2FA, account lockouts, access & permissions.",
    "network": "VPN, WiFi, ethernet, DNS, proxy, and general connectivity problems.",
    "hardware": "Physical devices: laptops, monitors, docks, keyboards/mice, printers, batteries.",
    "software": "Application installs, crashes, updates, licensing, and configuration.",
    "general": "Anything ambiguous or that does not clearly fit another category.",
}


@dataclass(frozen=True)
class Config:
    # agent_model drives routing + troubleshooting; gen_model (cheaper/faster)
    # drives bulk data generation and the simulated user in evals.
    agent_model: str = field(default_factory=lambda: os.getenv("AGENT_MODEL", "claude-sonnet-5"))
    gen_model: str = field(default_factory=lambda: os.getenv("GEN_MODEL", "claude-haiku-4-5-20251001"))
    judge_model: str = field(default_factory=lambda: os.getenv("JUDGE_MODEL", "claude-sonnet-5"))

    # Diagnostic-loop thresholds.
    max_attempts: int = 4
    route_conf_floor: float = 0.5   # below this the router falls back to "general"
    agent_conf_floor: float = 0.35  # a step below this counts toward the stuck streak
    stuck_streak: int = 2           # consecutive low-confidence steps => escalate

    def require_api_key(self) -> str:
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return key


CONFIG = Config()
