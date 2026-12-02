from __future__ import annotations

from .ir import Formula, GridPos, GridSpec, Label


def _cells_to_rectangles(
    cells: set[GridPos], max_x: int, max_y: int
) -> list[tuple[int, int, int, int]]:
    """Decompose a cell set into a disjoint cover of axis-aligned rectangles."""
    if not cells:
        return []

    rows: dict[int, list[int]] = {}
    for cell in cells:
        rows.setdefault(cell.y, []).append(cell.x)

    row_runs: dict[int, list[tuple[int, int]]] = {}
    for y, xs in rows.items():
        xs_sorted = sorted(xs)
        runs: list[tuple[int, int]] = []
        start = prev = xs_sorted[0]
        for x in xs_sorted[1:]:
            if x == prev + 1:
                prev = x
            else:
                runs.append((start, prev))
                start = prev = x
        runs.append((start, prev))
        row_runs[y] = runs

    run_lookup: dict[int, set[tuple[int, int]]] = {
        y: set(runs) for y, runs in row_runs.items()
    }

    used: set[tuple[int, tuple[int, int]]] = set()
    rectangles: list[tuple[int, int, int, int]] = []
    for y in sorted(row_runs):
        for run in row_runs[y]:
            if (y, run) in used:
                continue
            x_min, x_max = run
            y_max = y
            while (
                (y_max + 1) in run_lookup
                and run in run_lookup[y_max + 1]
                and (y_max + 1, run) not in used
            ):
                y_max += 1
                used.add((y_max, run))
            rectangles.append((x_min, x_max, y, y_max))

    return rectangles


def _rectangle_to_formula(
    rect: tuple[int, int, int, int], *, x_var: str, y_var: str
) -> str:
    """Convert a rectangle to a PRISM formula."""
    x_min, x_max, y_min, y_max = rect

    if x_min == x_max and y_min == y_max:
        # Single cell
        return f"({x_var}={x_min}&{y_var}={y_min})"
    elif x_min == x_max:
        # Vertical line
        return f"({x_var}={x_min}&{y_var}>={y_min}&{y_var}<={y_max})"
    elif y_min == y_max:
        # Horizontal line
        return f"({y_var}={y_min}&{x_var}>={x_min}&{x_var}<={x_max})"
    else:
        # Full rectangle
        return f"({x_var}>={x_min}&{x_var}<={x_max}&{y_var}>={y_min}&{y_var}<={y_max})"


def cell_disjunction(cells: set[GridPos], *, x_var: str, y_var: str) -> str:
    if not cells:
        return "false"

    # For small sets, use individual cell notation (more readable)
    if len(cells) <= 3:
        ordered = sorted(cells, key=lambda p: (p.y, p.x))
        return " | ".join(f"({x_var}={cell.x}&{y_var}={cell.y})" for cell in ordered)

    # For larger sets, decompose into rectangles
    max_x = max(p.x for p in cells)
    max_y = max(p.y for p in cells)
    rectangles = _cells_to_rectangles(cells, max_x, max_y)

    # Sort by position for consistent output
    rectangles.sort(key=lambda r: (r[2], r[0]))

    formulas = [
        _rectangle_to_formula(rect, x_var=x_var, y_var=y_var) for rect in rectangles
    ]
    return " | ".join(formulas)


def build_formulas(
    spec: GridSpec,
    restrictions: dict[str, set[GridPos]],
    *,
    adversary_specs=None,
) -> tuple[list[Formula], list[Label]]:
    agent = spec.agent.name
    x_var = f"x{agent}"
    y_var = f"y{agent}"

    formulas: list[Formula] = []
    labels: list[Label] = []

    formulas.extend(
        [
            Formula(
                f"{agent}CannotMoveNorth",
                cell_disjunction(restrictions["north"], x_var=x_var, y_var=y_var),
            ),
            Formula(
                f"{agent}CannotMoveEast",
                cell_disjunction(restrictions["east"], x_var=x_var, y_var=y_var),
            ),
            Formula(
                f"{agent}CannotMoveSouth",
                cell_disjunction(restrictions["south"], x_var=x_var, y_var=y_var),
            ),
            Formula(
                f"{agent}CannotMoveWest",
                cell_disjunction(restrictions["west"], x_var=x_var, y_var=y_var),
            ),
        ]
    )

    formulas.extend(
        [
            Formula(f"x{agent}E", f"({agent}CannotMoveEast ? {x_var} : {x_var}+1)"),
            Formula(f"y{agent}E", y_var),
            Formula(f"x{agent}N", x_var),
            Formula(f"y{agent}N", f"({agent}CannotMoveNorth ? {y_var} : {y_var}-1)"),
            Formula(f"x{agent}S", x_var),
            Formula(f"y{agent}S", f"({agent}CannotMoveSouth ? {y_var} : {y_var}+1)"),
            Formula(f"x{agent}W", f"({agent}CannotMoveWest ? {x_var} : {x_var}-1)"),
            Formula(f"y{agent}W", y_var),
        ]
    )

    formulas.extend(
        [
            Formula(
                f"{agent}IsOnSlipperyNorth",
                cell_disjunction(spec.slippery_north, x_var=x_var, y_var=y_var),
            ),
            Formula(
                f"{agent}IsOnSlipperyEast",
                cell_disjunction(spec.slippery_east, x_var=x_var, y_var=y_var),
            ),
            Formula(
                f"{agent}IsOnSlipperySouth",
                cell_disjunction(spec.slippery_south, x_var=x_var, y_var=y_var),
            ),
            Formula(
                f"{agent}IsOnSlipperyWest",
                cell_disjunction(spec.slippery_west, x_var=x_var, y_var=y_var),
            ),
            Formula(
                f"{agent}IsOnPlainSlippery",
                cell_disjunction(spec.slippery, x_var=x_var, y_var=y_var),
            ),
            Formula(
                f"{agent}IsOnSlippery",
                cell_disjunction(spec.all_slippery, x_var=x_var, y_var=y_var),
            ),
            Formula(
                f"{agent}IsInGoal",
                cell_disjunction(spec.goals, x_var=x_var, y_var=y_var),
            ),
            Formula(
                f"{agent}IsInLava",
                cell_disjunction(spec.lava, x_var=x_var, y_var=y_var),
            ),
        ]
    )

    # AgentCaught: agent shares a cell with any adversary
    if adversary_specs:
        caught_parts = [
            f"({x_var}=xAdv{adv.name} & {y_var}=yAdv{adv.name})"
            for adv in adversary_specs
        ]
        caught_expr = " | ".join(caught_parts)
        formulas.append(Formula("AgentCaught", caught_expr))
        terminal_expr = f"{agent}IsInGoal | {agent}IsInLava | {agent}Done | AgentCaught"
    else:
        terminal_expr = f"{agent}IsInGoal | {agent}IsInLava | {agent}Done"

    formulas.append(Formula(f"{agent}IsTerminal", terminal_expr))

    labels.extend(
        [
            Label(f"{agent}Goal", f"{agent}IsInGoal"),
            Label(f"{agent}Lava", f"{agent}IsInLava"),
            Label(f"{agent}Slippery", f"{agent}IsOnSlippery"),
        ]
    )

    if adversary_specs:
        labels.append(Label("AgentCaught", "AgentCaught"))

    return formulas, labels
