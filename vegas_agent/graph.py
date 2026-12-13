"""Online VEGAS graph: STAE, role planning, and interactive grounding."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from vegas_agent.nodes.candidate_typing import candidate_typing as candidate_typing_node
from vegas_agent.nodes.entity_mention_extraction import entity_mention_extraction as entity_mention_extraction_node
from vegas_agent.nodes.image_argument_extraction import image_argument_extraction as image_argument_extraction_node
from vegas_agent.nodes.text_argument_extraction import text_argument_extraction as text_argument_extraction_node
from vegas_agent.state import AgentState


def _has_text(state: AgentState) -> bool:
    return bool(str(state.get("text") or state.get("raw_text") or "").strip())


def _has_image(state: AgentState) -> bool:
    return bool(state.get("raw_image"))


def _route_from_start(state: AgentState) -> str:
    """Select the first useful stage for the available modalities."""
    if _has_image(state) and not _has_text(state):
        return "candidate_typing"
    return "entity_mention_extraction"


def _route_after_candidate_typing(state: AgentState) -> str:
    if _has_image(state) and not _has_text(state):
        return "image_argument_extraction"
    return "text_argument_extraction"


def _route_after_text_arguments(state: AgentState) -> str:
    if _has_text(state) and not _has_image(state):
        return END
    return "image_argument_extraction"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("entity_mention_extraction", entity_mention_extraction_node)
    graph.add_node("candidate_typing", candidate_typing_node)
    graph.add_node("text_argument_extraction", text_argument_extraction_node)
    graph.add_node("image_argument_extraction", image_argument_extraction_node)

    graph.add_conditional_edges(
        START,
        _route_from_start,
        {
            "entity_mention_extraction": "entity_mention_extraction",
            "candidate_typing": "candidate_typing",
        },
    )
    graph.add_edge("entity_mention_extraction", "candidate_typing")
    graph.add_conditional_edges(
        "candidate_typing",
        _route_after_candidate_typing,
        {
            "text_argument_extraction": "text_argument_extraction",
            "image_argument_extraction": "image_argument_extraction",
        },
    )
    graph.add_conditional_edges(
        "text_argument_extraction",
        _route_after_text_arguments,
        {
            END: END,
            "image_argument_extraction": "image_argument_extraction",
        },
    )
    graph.add_edge("image_argument_extraction", END)
    return graph.compile()


GraphState = AgentState
