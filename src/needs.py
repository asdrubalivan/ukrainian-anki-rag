from dataclasses import dataclass, field
from typing import Literal

NeedKind = Literal["grammar", "vocab", "prereq"]


@dataclass(frozen=True)
class CardNeed:
    kind: NeedKind
    query: str
    target_count: int = 5
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CardDraft:
    front: str
    back: str
    tags: list[str] = field(default_factory=list)
    source_kind: str = ""
