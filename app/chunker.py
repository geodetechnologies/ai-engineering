"""Structural chunker: one budget component = one chunk, no overlap or splitting."""

import tiktoken

from app.schemas import Budget, BudgetComponent, Chunk

# cl100k_base is the tokenizer of text-embedding-3-small.
_ENCODING = tiktoken.get_encoding("cl100k_base")


def _render(budget: Budget, component: BudgetComponent) -> str:
    # Parent context header: without it a component loses its client/sector.
    return (
        f"[Project: {budget.project_summary}]\n"
        f"[Client sector: {budget.client_metadata.sector} | "
        f"Year: {budget.year} | Main tech: {budget.main_technology}]\n"
        f"\n"
        f"Component: {component.name}\n"
        f"Description: {component.description}\n"
        f"Tech stack: {', '.join(component.tech_stack)}\n"
        f"Complexity: {component.complexity}\n"
        f"Estimated hours: {component.estimated_hours}"
    )


def chunk_budget(budget: Budget) -> list[Chunk]:
    chunks = []
    for component in budget.components:
        text = _render(budget, component)
        chunks.append(
            Chunk(
                chunk_id=f"{budget.budget_id}::{component.component_id}",
                text=text,
                metadata={
                    "budget_id": budget.budget_id,
                    "component_id": component.component_id,
                    "client_sector": budget.client_metadata.sector,
                    "main_technology": budget.main_technology,
                    "year": budget.year,
                    "complexity": component.complexity,
                    "estimated_hours": component.estimated_hours,
                },
                token_count=len(_ENCODING.encode(text)),
            )
        )
    return chunks
