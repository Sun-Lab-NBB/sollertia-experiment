from dataclasses import dataclass

import click

_EXPERIMENT_SERVER: str
_ASSETS_SERVER: str
_EXPERIMENT_SKILL: str
_MESOSCOPE_SKILL: str

@dataclass(frozen=True, slots=True)
class _AgentReplacement:
    server: str
    tools: str
    skill: str

_AGENT_REPLACEMENTS: dict[str, _AgentReplacement | None]

class AgentGuardedGroup(click.Group):
    group_class = type
    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]: ...
