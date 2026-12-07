"""Provides the consolidated 'sle' CLI entry point for the sollertia-experiment library."""

import os
from typing import Literal
import warnings

# Replaces the warning emitters with no-ops, silencing the deprecation warnings that the library's dependencies
# raise. A dependency raises its warnings while it is being imported, so this replacement precedes the import block
# below to take effect during the import phase.
warnings.warn_explicit = warnings.warn = lambda *_, **__: None

# Silences the benign Qt teardown warnings (e.g., "QObject::killTimer: Timers cannot be stopped from another thread")
# that OpenCV's Qt backend writes to stderr when the camera-preview windows are destroyed in the video acquisition
# subprocesses. The variable is set before any subprocess is spawned, so every child inherits it, and setdefault
# preserves any value the operator has already exported.
os.environ.setdefault("QT_LOGGING_RULES", "default.warning=false")

import click  # noqa: E402
from ataraxis_base_utilities import LogLevel, console  # noqa: E402

from .agent_guard import AgentGuardedGroup  # noqa: E402

_CONTEXT_SETTINGS: dict[str, int] = {"max_content_width": 120}
"""Ensures that displayed Click help messages are formatted according to the lab standard."""


@click.group("sle", cls=AgentGuardedGroup, context_settings=_CONTEXT_SETTINGS)
def sle_cli() -> None:
    """Serves as the consolidated entry point for the sollertia-experiment command-line interface.

    Exposes two operational command groups: 'get' for general, hardware-agnostic acquisition system discovery, and
    'mesoscope' for configuring, running, and managing the Mesoscope-VR data acquisition system. The 'mcp' command
    starts a single MCP server that exposes the tools backing both groups to AI agents.
    """


@sle_cli.command("mcp", context_settings=_CONTEXT_SETTINGS)
@click.option(
    "-t",
    "--transport",
    type=click.Choice(["stdio", "streamable-http"], case_sensitive=False),
    default="stdio",
    show_default=True,
    help="The MCP transport type to use.",
)
def mcp(transport: Literal["stdio", "streamable-http"]) -> None:
    """Starts the MCP server for agentic access to the 'sle get' and 'sle mesoscope' tools."""
    from .mcp_server import run_server  # noqa: PLC0415

    # The stdio transport carries the JSON-RPC message stream over stdout, which is also where the console writes
    # every message up to the WARNING level. Silencing the console keeps library output out of that stream, as a
    # single logged line renders the message it interleaves with unparsable for the connected client.
    if transport == "stdio":
        console.disable()
    else:
        console.echo(
            message=f"Starting the sollertia-experiment MCP server with the {transport} transport.",
            level=LogLevel.INFO,
        )

    run_server(transport=transport)


def _register_subcommands() -> None:
    """Imports and registers all subcommand groups on the top-level 'sle' Click group.

    The imports live in this helper rather than in the module's top-level import block so that the group
    registration is expressed in one place. The helper runs unconditionally at the end of this module, so importing
    the module always imports both subcommand groups.
    """
    from .get import get  # noqa: PLC0415
    from .mesoscope_vr import mesoscope  # noqa: PLC0415

    sle_cli.add_command(cmd=get)
    sle_cli.add_command(cmd=mesoscope)


_register_subcommands()
