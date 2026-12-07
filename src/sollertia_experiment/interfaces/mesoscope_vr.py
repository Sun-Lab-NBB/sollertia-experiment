"""Provides the 'sle mesoscope' command group for configuring, running, and managing the Mesoscope-VR data acquisition
system. The general, hardware-agnostic discovery commands are exposed separately via the 'sle get' command group.
"""

from pathlib import Path
from dataclasses import dataclass

import click
from ataraxis_base_utilities import LogLevel, console
from sollertia_shared_assets import SessionData, get_data_root

from .agent_guard import AgentGuardedGroup
from ..mesoscope_vr import (
    purge_session,
    experiment_logic,
    maintenance_logic,
    run_training_logic,
    lick_training_logic,
    window_checking_logic,
    check_dlc_project_task,
    check_mesoscope_bridge,
    preprocess_session_data,
    get_system_configuration,
    build_filesystem_paths_report,
    migrate_animal_between_projects,
    create_system_configuration_file,
    create_experiment_configuration_file,
)

_CONTEXT_SETTINGS: dict[str, int] = {"max_content_width": 120}
"""Ensures that displayed Click help messages are formatted according to the lab standard."""


@dataclass(frozen=True, slots=True)
class _SharedSessionParameters:
    """Bundles the options parsed on the 'run' group and shared across its 'window-checking', 'lick-training',
    'run-training', and 'experiment' subcommands.

    The group callback builds one of these from its options and stores it on the Click context, and each subcommand
    reads it back through the _pass_shared_parameters decorator. Each subcommand requires only the options its session
    consumes, so the 'window-checking' subcommand runs without the animal weight its session does not record.
    """

    user: str | None
    """The ID of the user supervising the session."""

    project: str | None
    """The name of the project to which the animal belongs."""

    animal: str | None
    """The ID of the animal undergoing the session."""

    animal_weight: float | None
    """The weight of the animal, in grams, at the beginning of the session."""

    def require_user(self) -> str:
        """Returns the supervising user's ID, raising a Click usage error when '--user' was not supplied."""
        if self.user is None:
            message = (
                "Unable to resolve the user supervising the session for the 'run' command. The '-u' / '--user' option "
                "must be supplied before the subcommand name, but it was omitted."
            )
            console.error(message=message, error=click.UsageError)
        return self.user

    def require_project(self) -> str:
        """Returns the project name, raising a Click usage error when '--project' was not supplied."""
        if self.project is None:
            message = (
                "Unable to resolve the project the animal belongs to for the 'run' command. The '-p' / '--project' "
                "option must be supplied before the subcommand name, but it was omitted."
            )
            console.error(message=message, error=click.UsageError)
        return self.project

    def require_animal(self) -> str:
        """Returns the animal's ID, raising a Click usage error when '--animal' was not supplied."""
        if self.animal is None:
            message = (
                "Unable to resolve the animal undergoing the session for the 'run' command. The '-a' / '--animal' "
                "option must be supplied before the subcommand name, but it was omitted."
            )
            console.error(message=message, error=click.UsageError)
        return self.animal

    def require_animal_weight(self) -> float:
        """Returns the animal's weight, raising a Click usage error when '--animal-weight' was not supplied."""
        if self.animal_weight is None:
            message = (
                "Unable to resolve the weight of the animal undergoing the session for the 'run' command. The '-w' / "
                "'--animal-weight' option must be supplied before the subcommand name, but it was omitted."
            )
            console.error(message=message, error=click.UsageError)
        return self.animal_weight


_pass_shared_parameters = click.make_pass_decorator(_SharedSessionParameters)
"""Injects the 'run' group's _SharedSessionParameters as the first argument of each of its subcommands."""


@click.group("mesoscope", cls=AgentGuardedGroup, context_settings=_CONTEXT_SETTINGS)
def mesoscope() -> None:
    """Configures, runs, and manages the Mesoscope-VR data acquisition system.

    This command group exposes every Mesoscope-VR-specific runtime: generating the system and experiment
    configuration files, performing system maintenance, checking the system configuration, the filesystem paths, and
    the mesoscope control bridge, running data acquisition sessions, and managing the data collected by the system.
    """


@mesoscope.group("configure")
def configure() -> None:
    """Generates Mesoscope-VR configuration files.

    Exposes two configuration targets: 'system' creates the data acquisition system configuration file that binds the
    host-machine to the Mesoscope-VR system, and 'experiment' creates per-experiment configuration files from Unity
    task templates.
    """


@configure.command("system")
def configure_system() -> None:
    """Creates the Mesoscope-VR data acquisition system configuration file under the working directory."""
    create_system_configuration_file()


@configure.command("experiment")
@click.option(
    "-p",
    "--project",
    type=str,
    required=True,
    help="The name of the project for which to generate the new experiment configuration file.",
)
@click.option(
    "-e",
    "--experiment",
    type=str,
    required=True,
    help="The name of the experiment for which to create the configuration file.",
)
@click.option(
    "-t",
    "--template",
    type=str,
    required=True,
    help="The name of the task template to use (filename without .yaml extension).",
)
@click.option(
    "-sc",
    "--state-count",
    type=int,
    default=1,
    show_default=True,
    help="The number of runtime states supported by the experiment.",
)
@click.option(
    "--reward-size",
    type=float,
    default=5.0,
    show_default=True,
    help="Default water reward volume in microliters for lick-type trials.",
)
@click.option(
    "--reward-tone-duration",
    type=int,
    default=300,
    show_default=True,
    help="Default reward tone duration in milliseconds for lick-type trials.",
)
@click.option(
    "--puff-duration",
    type=int,
    default=100,
    show_default=True,
    help="Default gas puff duration in milliseconds for occupancy-type trials.",
)
@click.option(
    "-f",
    "--force",
    is_flag=True,
    default=False,
    show_default=True,
    help="Determines whether to overwrite the experiment configuration file if it already exists.",
)
def configure_experiment(
    project: str,
    experiment: str,
    template: str,
    state_count: int,
    reward_size: float,
    reward_tone_duration: int,
    puff_duration: int,
    *,
    force: bool,
) -> None:
    """Creates a Mesoscope-VR experiment configuration from a task template under the configured data root."""
    create_experiment_configuration_file(
        project=project,
        experiment=experiment,
        template=template,
        state_count=state_count,
        reward_size=reward_size,
        reward_tone_duration=reward_tone_duration,
        puff_duration=puff_duration,
        overwrite=force,
    )


@mesoscope.command("maintain")
def maintain() -> None:
    """Runs the data acquisition system maintenance session.

    Calling this command exposes a GUI for directly interfacing with a small subset of the managed data acquisition
    system's components that require frequent maintenance. The session operates against the local hardware alone,
    writing nothing to the session tree or to long-term storage. It is designed to perform minor (day-to-day)
    maintenance tasks that do not require disassembling the system's components.
    """
    maintenance_logic()


@mesoscope.command("check-bridge")
def check_bridge() -> None:
    """Checks whether the ScanImagePC's runAcquisition control loop is reachable for Mesoscope imaging sessions.

    The runAcquisition function is a lock-in command loop the operator launches once on the ScanImagePC, and it arms
    and commands the Mesoscope over MQTT for the entire runtime. An unreachable bridge means it is not running.
    """
    try:
        reachable, status = check_mesoscope_bridge()
    except Exception as exception:
        message = f"Unable to check the mesoscope control interface. {exception}"
        console.echo(message=message, level=LogLevel.WARNING)
        return
    console.echo(message=status, level=LogLevel.SUCCESS if reachable else LogLevel.WARNING)


@mesoscope.command("check-mounts")
def check_mounts() -> None:
    """Verifies every filesystem path declared in the Mesoscope-VR system configuration file.

    The check covers the platform data root, the mesoscope acquisition directory, every configured long-term storage
    destination, the two stored camera configuration files, and the DeepLabCut project that drives face-camera
    inference. A path belonging to a feature the host leaves switched off passes the check as not configured.
    """
    try:
        system_configuration = get_system_configuration()
    except Exception as exception:
        message = f"Unable to check the Mesoscope-VR filesystem paths. {exception}"
        console.echo(message=message, level=LogLevel.WARNING)
        return

    paths = build_filesystem_paths_report(configuration=system_configuration)
    for name, report in paths.items():
        passed = bool(report.get("ok", False))
        error = report.get("error", "")
        # An unset path is stored as the current working directory, so rendering its stored value would name that
        # directory as a verified path. The platform data root report carries no 'configured' key, since the platform
        # rather than this system configuration owns that path, so a missing key names an always-configured path.
        location = report["path"] if report.get("configured", True) else "(not configured)"
        status = f"{name}: {location or '(not set)'} | {'OK' if passed else 'FAIL'}"
        console.echo(
            message=f"{status} | {error}" if error else status,
            level=LogLevel.INFO if passed else LogLevel.WARNING,
        )

    passed_count = sum(1 for report in paths.values() if report.get("ok", False))
    message = f"Passed checks: {passed_count} out of {len(paths)} filesystem path(s)."
    console.echo(message=message, level=LogLevel.SUCCESS if passed_count == len(paths) else LogLevel.WARNING)


@mesoscope.command("validate-config")
def validate_config() -> None:
    """Validates the Mesoscope-VR system configuration file and reports every issue it carries.

    Beyond checking each filesystem path the configuration declares, this command verifies that a configured
    DeepLabCut project is able to produce the eye-tracking predictions accepted by session preprocessing.
    """
    try:
        system_configuration = get_system_configuration()
    except Exception as exception:
        message = f"Unable to validate the Mesoscope-VR system configuration. {exception}"
        console.echo(message=message, level=LogLevel.WARNING)
        return

    paths = build_filesystem_paths_report(configuration=system_configuration)
    issues = [
        f"{name}: {report.get('error', 'not ok')}" for name, report in paths.items() if not report.get("ok", False)
    ]

    # The face-camera inference contract reaches past the project file resolving, so a project that resolves is
    # inspected further. An unset or unreadable project is already covered by the path report above.
    if system_configuration.video_tracking.dlc_project_path != Path() and paths["dlc_project"].get("ok", False):
        task_issue = check_dlc_project_task(project_path=system_configuration.video_tracking.dlc_project_path)
        if task_issue is not None:
            issues.append(f"dlc_project: {task_issue}")

    if not issues:
        message = f"The {system_configuration.name} system configuration is valid."
        console.echo(message=message, level=LogLevel.SUCCESS)
        return

    message = f"The {system_configuration.name} system configuration carries {len(issues)} issue(s):"
    console.echo(message=message, level=LogLevel.WARNING)
    for issue in issues:
        console.echo(message=issue, level=LogLevel.WARNING)


@mesoscope.group("run")
@click.option(
    "-u",
    "--user",
    type=str,
    default=None,
    help="The ID of the user supervising the session.",
)
@click.option(
    "-p",
    "--project",
    type=str,
    default=None,
    help="The name of the project to which the animal belongs.",
)
@click.option(
    "-a",
    "--animal",
    type=str,
    default=None,
    help="The ID of the animal undergoing the session.",
)
@click.option(
    "-w",
    "--animal-weight",
    type=float,
    default=None,
    help="The weight of the animal, in grams, at the beginning of the session.",
)
@click.pass_context
def run(
    context: click.Context,
    user: str | None,
    project: str | None,
    animal: str | None,
    animal_weight: float | None,
) -> None:
    """Runs the specified data acquisition session for the target animal and project combination.

    The user, project, animal, and animal weight are parsed on this group and shared by every subcommand, so they must
    be given before the subcommand name.
    """
    context.obj = _SharedSessionParameters(user=user, project=project, animal=animal, animal_weight=animal_weight)


@run.command("window-checking")
@_pass_shared_parameters
def window_checking(shared: _SharedSessionParameters) -> None:
    """Runs the cranial window quality checking session.

    The primary purpose of the cranial window quality checking session is to ensure that the animal is suitable for
    collecting high-quality brain activity data. Additionally, the session is used to generate the animal-specific data
    acquisition system configuration reused during all future data acquisition sessions to fine-tune the system
    to work for the target animal.
    """
    window_checking_logic(
        experimenter=shared.require_user(),
        project_name=shared.require_project(),
        animal_id=shared.require_animal(),
    )


@run.command("lick-training")
@click.option(
    "-t",
    "--maximum-time",
    type=int,
    help=(
        "The maximum time to run the training session, in minutes. When omitted, reuses the previous session's "
        "value for this animal, or 20 minutes if there is none."
    ),
)
@click.option(
    "-min",
    "--minimum-delay",
    type=int,
    help=(
        "The minimum number of seconds that has to pass between two consecutive reward deliveries during training. "
        "When omitted, reuses the previous session's value for this animal, or 6 seconds if there is none."
    ),
)
@click.option(
    "-max",
    "--maximum-delay",
    type=int,
    help=(
        "The maximum number of seconds that can pass between two consecutive reward deliveries during training. "
        "When omitted, reuses the previous session's value for this animal, or 18 seconds if there is none."
    ),
)
@click.option(
    "-v",
    "--maximum-volume",
    type=float,
    help=(
        "The maximum volume of water, in milliliters, that can be delivered during training. When omitted, reuses "
        "the previous session's value for this animal, or 1.0 mL if there is none."
    ),
)
@click.option(
    "-ur",
    "--unconsumed-rewards",
    type=int,
    help=(
        "The maximum number of rewards that can be delivered without the animal consuming them. If the unconsumed "
        "reward count reaches this threshold, the system stops delivering new water rewards until the animal consumes "
        "the already delivered rewards. Setting this argument to 0 removes the limit, so any number of rewards can "
        "remain unconsumed. When omitted, reuses the previous session's value for this animal, or 1 if there is "
        "none."
    ),
)
@_pass_shared_parameters
def lick_training(
    shared: _SharedSessionParameters,
    maximum_time: int | None,
    minimum_delay: int | None,
    maximum_delay: int | None,
    maximum_volume: float | None,
    unconsumed_rewards: int | None,
) -> None:
    """Runs the lick training session.

    Lick training is the first phase of preparing the animal for experiment sessions, and is usually
    carried out over the first two days of the pre-experiment training sequence. This session teaches the animal to
    operate the lick-port and associate licking at the port with water delivery.
    """
    lick_training_logic(
        experimenter=shared.require_user(),
        project_name=shared.require_project(),
        animal_id=shared.require_animal(),
        animal_weight=shared.require_animal_weight(),
        minimum_reward_delay=minimum_delay,
        maximum_reward_delay=maximum_delay,
        maximum_water_volume=maximum_volume,
        maximum_training_time=maximum_time,
        maximum_unconsumed_rewards=unconsumed_rewards,
    )


@run.command("run-training")
@click.option(
    "-t",
    "--maximum-time",
    type=int,
    help=(
        "The maximum time to run the training session, in minutes. Must be greater than 0. When omitted, reuses "
        "the previous session's value for this animal, or 40 minutes if there is none."
    ),
)
@click.option(
    "-is",
    "--initial-speed",
    type=float,
    help=(
        "The initial speed, in centimeters per second, the animal must maintain to obtain water rewards. "
        "When omitted, reuses the previous session's value for this animal, or 0.8 cm/s if there is none."
    ),
)
@click.option(
    "-id",
    "--initial-duration",
    type=float,
    help=(
        "The initial duration, in seconds, the animal must maintain above-threshold running speed to obtain water "
        "rewards. When omitted, reuses the previous session's value for this animal, or 1.5 seconds if there is "
        "none."
    ),
)
@click.option(
    "-it",
    "--increase-threshold",
    type=float,
    help=(
        "The volume of water delivered to the animal, in milliliters, after which the speed and duration thresholds "
        "are increased by the specified step-sizes. This is used to make the training progressively harder for the "
        "animal over the course of the training session. When omitted, reuses the previous session's value for "
        "this animal, or 0.1 mL if there is none."
    ),
)
@click.option(
    "-ss",
    "--speed-step",
    type=float,
    help=(
        "The amount, in centimeters per second, to increase the speed threshold each time the animal receives the "
        "volume of water specified by the 'increase-threshold' parameter. When omitted, reuses the previous "
        "session's value for this animal, or 0.05 cm/s if there is none."
    ),
)
@click.option(
    "-ds",
    "--duration-step",
    type=float,
    help=(
        "The amount, in seconds, to increase the duration threshold each time the animal receives the volume of water "
        "specified by the 'increase-threshold' parameter. When omitted, reuses the previous session's value for "
        "this animal, or 0.1 seconds if there is none."
    ),
)
@click.option(
    "-v",
    "--maximum-volume",
    type=float,
    help=(
        "The maximum volume of water, in milliliters, that can be delivered during training. When omitted, reuses "
        "the previous session's value for this animal, or 1.0 mL if there is none."
    ),
)
@click.option(
    "-mit",
    "--maximum-idle-time",
    type=float,
    help=(
        "The maximum time, in seconds, the animal is allowed to maintain the speed that is below the speed threshold "
        "and still receive the water reward. Setting this argument to 0 forces the animal to maintain the "
        "above-threshold speed at all times. When omitted, reuses the previous session's value for this animal, "
        "or 0.3 seconds if there is none."
    ),
)
@click.option(
    "-ur",
    "--unconsumed-rewards",
    type=int,
    help=(
        "The maximum number of rewards that can be delivered without the animal consuming them. If the unconsumed "
        "reward count reaches this threshold, the system stops delivering new water rewards until the animal consumes "
        "the already delivered rewards. Setting this argument to 0 removes the limit, so any number of rewards can "
        "remain unconsumed. When omitted, reuses the previous session's value for this animal, or 1 if there is "
        "none."
    ),
)
@_pass_shared_parameters
def run_training(
    shared: _SharedSessionParameters,
    maximum_time: int | None,
    initial_speed: float | None,
    initial_duration: float | None,
    increase_threshold: float | None,
    speed_step: float | None,
    duration_step: float | None,
    maximum_volume: float | None,
    maximum_idle_time: float | None,
    unconsumed_rewards: int | None,
) -> None:
    """Runs the run training session.

    Run training is the second phase of preparing the animal for experiment sessions, and is usually carried out over
    the five days following the lick training sessions. This session teaches the animal to run on the wheel treadmill
    while being head-fixed and associate getting water rewards with running on the treadmill. Over the course of
    training, the task requirements are adjusted to prepare the animal to perform as many laps as possible during
    experiment sessions lasting ~60 minutes.
    """
    run_training_logic(
        experimenter=shared.require_user(),
        project_name=shared.require_project(),
        animal_id=shared.require_animal(),
        animal_weight=shared.require_animal_weight(),
        initial_speed_threshold=initial_speed,
        initial_duration_threshold=initial_duration,
        speed_increase_step=speed_step,
        duration_increase_step=duration_step,
        increase_threshold=increase_threshold,
        maximum_water_volume=maximum_volume,
        maximum_training_time=maximum_time,
        maximum_unconsumed_rewards=unconsumed_rewards,
        maximum_idle_time=maximum_idle_time,
    )


@run.command("experiment")
@click.option(
    "-e",
    "--experiment",
    type=str,
    required=True,
    help="The name of the experiment to carry out during runtime.",
)
@click.option(
    "-ur",
    "--unconsumed-rewards",
    type=int,
    help=(
        "The maximum number of rewards that can be delivered without the animal consuming them. If the unconsumed "
        "reward count reaches this threshold, the system stops delivering new water rewards until the animal consumes "
        "the already delivered rewards. Setting this argument to 0 removes the limit, so any number of rewards can "
        "remain unconsumed. When omitted, reuses the previous session's value for this animal, or 1 if there is "
        "none."
    ),
)
@_pass_shared_parameters
def run_experiment(shared: _SharedSessionParameters, experiment: str, unconsumed_rewards: int | None) -> None:
    """Runs the specified experiment session.

    Experiment runtimes are carried out after the lick and run training sessions. This command runs any experiment
    configuration supported by the data acquisition system managed by the host-machine. To create a new experiment
    configuration for the local data-acquisition system, use the 'sle mesoscope configure experiment' subcommand.
    """
    experiment_logic(
        experimenter=shared.require_user(),
        project_name=shared.require_project(),
        experiment_name=experiment,
        animal_id=shared.require_animal(),
        animal_weight=shared.require_animal_weight(),
        maximum_unconsumed_rewards=unconsumed_rewards,
    )


@mesoscope.command("preprocess")
@click.option(
    "-sp",
    "--session-path",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    required=True,
    prompt="Enter the path to the target data acquisition session's directory: ",
    help="The path to the data acquisition session's directory to preprocess.",
)
def preprocess(session_path: Path) -> None:
    """Preprocesses the target session's data stored on the data acquisition system's host-machine."""
    system_configuration = get_system_configuration()

    # Both operands are normalized before the containment check below, since a '..' segment or a symlink would otherwise
    # route an out-of-root session past the check, or refuse an in-root session reached through a link.
    data_root = get_data_root().resolve()
    resolved_session_path = session_path.resolve()

    # Prevents using this command on sessions that are not stored on the local host-machine, but accessible to its
    # filesystem. Specifically, prevents working with sessions stored on long-term storage destinations.
    message = (
        f"Unable to preprocess the session's directory stored at the {resolved_session_path} path. The session's "
        f"directory must be located inside the data root of the {system_configuration.name} data acquisition system "
        f"({data_root})."
    )
    if not resolved_session_path.is_relative_to(data_root):
        console.error(message=message, error=FileNotFoundError)

    session_data = SessionData.load(session_path=resolved_session_path)
    preprocess_session_data(session_data=session_data)


@mesoscope.command("delete")
@click.option(
    "-sp",
    "--session-path",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    required=True,
    prompt="Enter the path to the target data acquisition session's directory: ",
    help="The path to the data acquisition session's directory to remove.",
)
def delete(session_path: Path) -> None:
    """Removes the target session's data from all destinations accessible to the data acquisition system.

    This is an extremely dangerous command that can potentially delete valuable data if used carelessly. This command
    removes the session's data from all machines of the data acquisition system and all long-term storage destinations
    accessible to the data acquisition system.
    """
    system_configuration = get_system_configuration()

    # Both operands are normalized before the containment check below, since a '..' segment or a symlink would otherwise
    # route an out-of-root session past the check, or refuse an in-root session reached through a link.
    data_root = get_data_root().resolve()
    resolved_session_path = session_path.resolve()

    # Ensures that the command can only target sessions stored on the local host-machine. While this does not make the
    # command safe, it reduces the risk of accidentally removing valid scientific data.
    message = (
        f"Unable to delete the session's directory stored at the {resolved_session_path} path. The session's directory "
        f"must be located inside the data root of the {system_configuration.name} data acquisition system "
        f"({data_root})."
    )
    if not resolved_session_path.is_relative_to(data_root):
        console.error(message=message, error=FileNotFoundError)

    session_data = SessionData.load(session_path=resolved_session_path)
    purge_session(session_data=session_data)


@mesoscope.command("migrate")
@click.option(
    "-s",
    "--source",
    type=str,
    required=True,
    help="The name of the project from which to migrate the data.",
)
@click.option(
    "-d",
    "--destination",
    type=str,
    required=True,
    help="The name of the project to which to migrate the data.",
)
@click.option(
    "-a",
    "--animal",
    type=str,
    required=True,
    help="The ID of the animal whose data to migrate.",
)
def migrate(source: str, destination: str, animal: str) -> None:
    """Transfers all sessions for the specified animal from the source project to the target project."""
    migrate_animal_between_projects(source_project=source, target_project=destination, animal=animal)
