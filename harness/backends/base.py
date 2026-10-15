"""Backend interface (D-003a). Every inference runtime implements this."""
from __future__ import annotations

from typing import Dict, List, Optional


class Backend:
    name = "base"

    def start(self, model: dict) -> None:
        raise NotImplementedError

    def chat(self, messages: List[dict], tools: List[dict], gen: dict) -> dict:
        """Return {content, reasoning, tool_calls:[{id,name,arguments(str)}], finish_reason,
        prompt_tokens, completion_tokens, timings:{...}, raw}."""
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def info(self) -> Dict[str, Optional[str]]:
        return {"backend": self.name}

    def pid(self) -> Optional[int]:
        return None
