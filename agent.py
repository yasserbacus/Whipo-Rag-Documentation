"""LangGraph agent: Claude searches the documents and answers with citations."""

import operator
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

import config
from llm import ask_claude
from skills.cited_answer import REFUSAL_REPLY, SYSTEM_PROMPT
from tools.search_documents import SEARCH_TOOL, run_search_tool


class AgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]


def tool_calls(message: dict) -> list[dict]:
    return [block for block in message["content"] if block["type"] == "tool_use"]


def call_model(state: AgentState) -> dict:
    response = ask_claude(
        state["messages"],
        effort=config.AGENT_EFFORT,
        system=SYSTEM_PROMPT,
        tools=[SEARCH_TOOL],
        cache_control={"type": "ephemeral"},
    )
    if response.stop_reason == "refusal":
        content = [{"type": "text", "text": REFUSAL_REPLY}]
    else:
        content = [block.to_dict() for block in response.content]
    return {"messages": [{"role": "assistant", "content": content}]}


def run_searches(state: AgentState) -> dict:
    with ThreadPoolExecutor() as pool:
        tool_results = list(
            pool.map(run_search_tool, tool_calls(state["messages"][-1]))
        )
    return {"messages": [{"role": "user", "content": tool_results}]}


def route(state: AgentState) -> str:
    return "run_searches" if tool_calls(state["messages"][-1]) else END


def _build_graph():
    builder = StateGraph(AgentState)
    builder.add_node(call_model)
    builder.add_node(run_searches)
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", route, ["run_searches", END])
    builder.add_edge("run_searches", "call_model")
    return builder.compile(checkpointer=InMemorySaver())


_graph = _build_graph()


def ask(question: str, thread_id: str) -> Iterator[dict]:
    run_config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": config.AGENT_STEP_LIMIT,
    }
    question_message = {"messages": [{"role": "user", "content": question}]}
    for update in _graph.stream(question_message, run_config, stream_mode="updates"):
        if "call_model" in update:
            yield update["call_model"]["messages"][-1]
