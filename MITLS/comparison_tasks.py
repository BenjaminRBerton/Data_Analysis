"""Task inclusion rules shared by the aggregate and comparison reports."""


def comparison_task_indices(tasks):
    """Return indices of comparable tasks in an ordered list of (object, value) pairs."""
    indices = []
    for index, task in enumerate(tasks):
        if task == ('Climb rate', 'CHECK POSITIVE'):
            continue
        # An engine failure can occur before or after the normal gear-up step.
        # The emergency gear-up step itself is followed by the V2 airspeed check.
        if (
            task == ('LANDING GEAR', 'UP')
            and index + 1 < len(tasks)
            and tasks[index + 1] == ('Climb', 'TO A SAFE ALTITUDE')
        ):
            continue
        indices.append(index)
    return indices
