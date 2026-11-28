"""Twin designs available to the framework (`--twin`). Each is a NATIVE twin with its own input / output
format (declared in its `SPEC`); `make_twin` sandwiches it between the two processors of adapter.py.

| name      | paper                                                       | level     | capabilities |
|-----------|-------------------------------------------------------------|-----------|--------------|
| persona   | Argyle et al. 2023, Political Analysis ("silicon samples")  | lightest  | L0           |
| agent     | Park et al. 2023, UIST ("Generative Agents")                | heaviest  | L0, L1, L2   |

Adding a design: write (or import) the twin as it is, give it a `TwinSpec`, register it here.
"""

from __future__ import annotations

from twinconv.adapter import AdaptedTwin, InputProcessor
from twinconv.twins.agent import GenerativeAgentTwin
from twinconv.twins.persona import PersonaTwin

REGISTRY = {"persona": PersonaTwin, "agent": GenerativeAgentTwin}


def make_twin(design: str, person, llm, **kw) -> AdaptedTwin:
    if design not in REGISTRY:
        raise ValueError(f"unknown twin design {design!r}; available: {sorted(REGISTRY)}")
    cls = REGISTRY[design]
    native = cls(InputProcessor(cls.SPEC).profile(person), llm, **kw)
    return AdaptedTwin(native, cls.SPEC, person)
