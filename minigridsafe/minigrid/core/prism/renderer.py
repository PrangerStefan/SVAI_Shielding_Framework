from __future__ import annotations

from .ir import Formula, Label, PrismModel


def render_model(model: PrismModel) -> str:
    sections: list[str] = [model.model_type, ""]

    if model.formulas:
        sections.extend(render_formulas(model.formulas))
        sections.append("")

    if model.labels:
        sections.extend(render_labels(model.labels))
        sections.append("")

    if model.init_expr is not None:
        sections.extend(render_init(model.init_expr))
        sections.append("")
    sections.extend(model.modules)

    if model.player_blocks:
        sections.append("")
        sections.extend(model.player_blocks)

    return "\n".join(sections).rstrip() + "\n"


def render_formulas(formulas: list[Formula]) -> list[str]:
    return [f"formula {formula.name} = {formula.expr};" for formula in formulas]


def render_labels(labels: list[Label]) -> list[str]:
    return [f'label "{label.name}" = {label.expr};' for label in labels]

def render_init(expr: str) -> list[str]:
    return ["init", f"  {expr}", "endinit"]


