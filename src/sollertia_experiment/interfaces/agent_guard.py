"""Provides the Click group that refuses AI agent calls to the CLI commands replaced by MCP tools."""

from dataclasses import dataclass

import click
from ataraxis_base_utilities import guard_agent_call

_EXPERIMENT_SERVER: str = "sollertia-experiment"
"""The name of the MCP server that exposes the 'sle get' and 'sle mesoscope' tools."""

_ASSETS_SERVER: str = "sollertia-shared-assets"
"""The name of the MCP server that exposes the experiment configuration authoring tools."""

_EXPERIMENT_SKILL: str = "experiment:cli-reference"
"""The name of the skill that documents the 'sle' and 'sle get' commands."""

_MESOSCOPE_SKILL: str = "mesoscope:mesoscope-vr-cli-reference"
"""The name of the skill that documents the 'sle mesoscope' commands."""


@dataclass(frozen=True, slots=True)
class _AgentReplacement:
    """Names the MCP tools that replace one CLI command for AI agents."""

    server: str
    """The name of the MCP server that exposes the replacing tools."""

    tools: str
    """The replacing MCP tools, phrased for the refusal message."""

    skill: str
    """The name of the skill that documents when an AI agent may run the command."""


_AGENT_REPLACEMENTS: dict[str, _AgentReplacement | None] = {
    "sle mcp": None,
    "sle get zaber": _AgentReplacement(
        server=_EXPERIMENT_SERVER, tools="the get_zaber_devices_tool tool", skill=_EXPERIMENT_SKILL
    ),
    "sle get cameras": None,
    "sle get controllers": None,
    "sle get ports": None,
    "sle get unity": _AgentReplacement(
        server=_EXPERIMENT_SERVER, tools="the check_unity_bridge_tool tool", skill=_EXPERIMENT_SKILL
    ),
    "sle get checksum": _AgentReplacement(
        server=_EXPERIMENT_SERVER, tools="the get_checksum_tool tool", skill=_EXPERIMENT_SKILL
    ),
    "sle mesoscope configure system": _AgentReplacement(
        server=_EXPERIMENT_SERVER, tools="the write_system_configuration_tool tool", skill=_MESOSCOPE_SKILL
    ),
    "sle mesoscope configure experiment": _AgentReplacement(
        server=_ASSETS_SERVER, tools="the create_experiment_from_vr_template_tool tool", skill=_MESOSCOPE_SKILL
    ),
    "sle mesoscope maintain": None,
    "sle mesoscope check-bridge": _AgentReplacement(
        server=_EXPERIMENT_SERVER, tools="the check_mesoscope_bridge_tool tool", skill=_MESOSCOPE_SKILL
    ),
    "sle mesoscope check-mounts": _AgentReplacement(
        server=_EXPERIMENT_SERVER, tools="the check_system_mounts_tool tool", skill=_MESOSCOPE_SKILL
    ),
    "sle mesoscope validate-config": _AgentReplacement(
        server=_EXPERIMENT_SERVER, tools="the validate_system_configuration_tool tool", skill=_MESOSCOPE_SKILL
    ),
    "sle mesoscope run window-checking": None,
    "sle mesoscope run lick-training": None,
    "sle mesoscope run run-training": None,
    "sle mesoscope run experiment": None,
    "sle mesoscope preprocess": _AgentReplacement(
        server=_EXPERIMENT_SERVER, tools="the preprocess_session_tool tool", skill=_MESOSCOPE_SKILL
    ),
    "sle mesoscope delete": _AgentReplacement(
        server=_EXPERIMENT_SERVER, tools="the delete_session_tool tool", skill=_MESOSCOPE_SKILL
    ),
    "sle mesoscope migrate": _AgentReplacement(
        server=_EXPERIMENT_SERVER, tools="the migrate_animal_tool tool", skill=_MESOSCOPE_SKILL
    ),
}
"""Maps the full name of every CLI command to the MCP tools that replace it for AI agents, or to None for a command
that AI agents may run."""


class AgentGuardedGroup(click.Group):
    """Refuses an AI agent's call to any subcommand replaced by an MCP tool."""

    group_class = type
    """Makes every subgroup declared through this group's group() decorator a guarded group as well."""

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        """Resolves the called subcommand, refusing an AI agent's call to a command replaced by an MCP tool.

        Args:
            ctx: The context of this group's invocation.
            args: The remaining command-line arguments, starting with the subcommand name.

        Returns:
            A tuple of the subcommand name, the subcommand, and the arguments that follow the subcommand name.

        Raises:
            PermissionError: If an AI agent calls a command replaced by an MCP tool.
        """
        name, command, remaining = super().resolve_command(ctx=ctx, args=args)
        if command is None or isinstance(command, click.Group):
            return name, command, remaining

        command_path = f"{ctx.command.name} {command.name}"
        parent = ctx.parent
        while parent is not None:
            command_path = f"{parent.command.name} {command_path}"
            parent = parent.parent

        replacement = _AGENT_REPLACEMENTS[command_path]
        if replacement is not None:
            # Forwards only Click's own help flags, since the guard lets through any call carrying '-h', which this
            # CLI never treats as a help request.
            guard_agent_call(
                server=replacement.server,
                command=command_path,
                replacement=replacement.tools,
                skill=replacement.skill,
                arguments=[argument for argument in remaining if argument in ctx.help_option_names],
            )
        return name, command, remaining
