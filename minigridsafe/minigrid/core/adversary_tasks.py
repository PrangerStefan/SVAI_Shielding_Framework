from __future__ import annotations


class TaskSpec:
    def to_task(self, target_module):
        raise NotImplementedError


class GoTo(TaskSpec):
    def __init__(self, goal_position: tuple[int, int]):
        self.goal_position = tuple(goal_position)

    def to_task(self, target_module):
        return target_module.GoTo(self.goal_position)

    def __repr__(self) -> str:
        return f"Task: GoTo(goal_position={self.goal_position})"


class FollowPlayer(TaskSpec):
    def __init__(self, duration: int = 0):
        self.duration = duration

    def to_task(self, target_module):
        return target_module.FollowPlayer(duration=self.duration)

    def __repr__(self) -> str:
        return f"Task: FollowPlayer(duration={self.duration})"


class DoNothing(TaskSpec):
    def __init__(self, duration: int = 0):
        self.duration = duration

    def to_task(self, target_module):
        return target_module.DoNothing(duration=self.duration)

    def __repr__(self) -> str:
        return f"Task: DoNothing(duration={self.duration})"


class DoRandom(TaskSpec):
    def __init__(self, duration: int = 0):
        self.duration = duration

    def to_task(self, target_module):
        return target_module.DoRandom(duration=self.duration)

    def __repr__(self) -> str:
        return f"Task: DoRandom(duration={self.duration})"


def normalize_task(task):
    """
    Convert built-in backend task objects into neutral task specs.
    Unknown/custom tasks are left untouched.
    """
    if isinstance(task, TaskSpec):
        return task

    cls_name = task.__class__.__name__

    if cls_name == "GoTo":
        return GoTo(tuple(task.goal_position))

    if cls_name == "FollowPlayer":
        return FollowPlayer(duration=getattr(task, "duration", 0))

    if cls_name == "DoNothing":
        return DoNothing(duration=getattr(task, "duration", 0))

    if cls_name == "DoRandom":
        return DoRandom(duration=getattr(task, "duration", 0))

    return task


def materialize_task(task, target_module):
    """
    Convert a neutral task spec into the concrete task class required by the
    bound backend module. Unknown/custom tasks are passed through.
    """
    if isinstance(task, TaskSpec):
        return task.to_task(target_module)

    if task.__class__.__module__ == target_module.__name__:
        return task

    normalized = normalize_task(task)
    if isinstance(normalized, TaskSpec):
        return normalized.to_task(target_module)

    return task


__all__ = [
    "TaskSpec",
    "GoTo",
    "FollowPlayer",
    "DoNothing",
    "DoRandom",
    "normalize_task",
    "materialize_task",
]
