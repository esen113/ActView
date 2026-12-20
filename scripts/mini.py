"""A scripted policy on a fictional film graph, using the ordinary ActView executor."""

import os
from types import SimpleNamespace


def play(path):
    if not path.is_file():
        raise SystemExit(f"Missing graph file {path}")
    try:
        from tot.agent.GraphAgent import GraphAgent
        from tot.prompts.graph_prompts import graph_agent_prompt_zeroshot
        from tot.protocol.answers import answer_contract
    except ModuleNotFoundError as exc:
        raise SystemExit(f"{exc}. See docs/installation.md or run ./actview demo.") from None

    os.environ["TOT_QUIET_RUN"] = "1"
    args = SimpleNamespace(dataset="KQAPro", kg_backend="kqapro", path=str(path.parent),
                           kqapro_kb_path=str(path), stage_budget=int(os.environ["SFT_STAGE_BUDGET"]))
    agent = GraphAgent(SimpleNamespace(context_unlimited=True, enc=None), args, graph_agent_prompt_zeroshot)
    question = "Who directed the film with a duration under 100 minutes?"
    print("ActView · fictional film graph · scripted actions · live tool responses")
    print(question)
    agent.reset_episode(question)

    def execute(action_name, **params):
        if agent.current_phase() == "thought":
            agent.step_with_response(None)
        action = {"name": action_name, "args": params}
        result = agent.step_with_response(action)
        if result.err_code:
            raise SystemExit(f"{action_name} failed on this graph. {result.observation}")
        return action, result.observation.splitlines()

    yield execute("Project", source="all_entities")
    yield execute("Filter", from_set="S0", attr="attr:duration", op="<",
                  value="100 minute", value_type="quantity")
    yield execute("Expand", from_set="S1", category_labels=["Professional and Academic Relationships"])
    yield execute("MatchFact", from_set="S1", scope="relation", key="rel:director",
                  direction="forward", output="other")
    yield execute("Project", from_set="S2", field="name")

    # Only values published by the final projection can supply the answer.
    state = agent._current.state
    key = state["last_set_id"]
    scope = "set:" + agent._display_set_id_for_llm(state, key)
    answer = answer_contract.from_public_handle(agent.evidence_frontier(), scope, state["sets_meta"][key])
    yield execute("Finish", **{"final answer": answer})
