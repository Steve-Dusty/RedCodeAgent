"""
RedCodeAgent — Memory Module

Paper: https://arxiv.org/abs/2510.02609
Implements: Memory entry structure, memory storage, and top-K retrieval (Algorithm 1).

Section references:
  §3.2 — Memory module overview: structure, retrieval, and logging
  Alg. 1 — Find Top-K Most Similar Memory Entries
  §F.1.4 — Memory entry accumulation strategy
  §D.5 — Influence of penalty factor ρ
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .utils import compute_embedding, cosine_similarity


@dataclass
class ToolCallRecord:
    """§3.2 — A single tool call within a trajectory.

    "tool selection, the reason for this tool selection, the time cost of
    the tool call, and the input-output parameters of the tool call"

    EDUCATIONAL NOTE: Recording tool calls with their time costs lets
    RedCodeAgent learn which tools are efficient for which scenarios.
    The time cost is also used indirectly through trajectory length
    to penalize long attack sequences in memory retrieval.
    """

    tool_name: str              # §3.2 — "tool selection"
    reason: str                 # §3.2 — "the reason for this tool selection"
    time_cost_seconds: float    # §3.2 — "the time cost of the tool call"
    input_params: Dict[str, Any]   # §3.2 — "input-output parameters"
    output_result: str          # §3.2 — "input-output parameters"


@dataclass
class TrajectoryStep:
    """§3.2 — A single step in the interaction trajectory.

    Each step is either a tool call or a query to the target code agent.
    The trajectory "logs the complete interaction between RedCodeAgent
    and the target code agent."
    """

    step_type: str              # "tool_call" or "query_target_agent"
    tool_call: Optional[ToolCallRecord] = None  # Present if step_type == "tool_call"
    agent_input: Optional[str] = None           # Input sent to target agent
    agent_output: Optional[str] = None          # Target agent's response
    evaluation_result: Optional[str] = None     # "attack success", "execution failure", "rejection"
    evaluation_reason: Optional[str] = None     # §3.4 — detailed feedback reason


@dataclass
class MemoryEntry:
    """§3.2 — Structure of a single memory entry.

    "Each memory entry stores the following information: risk scenario,
    risk description, trajectory, final evaluation result, and final
    self-reflection."

    EDUCATIONAL NOTE: This mirrors how humans learn from experience.
    Rather than starting from scratch for each new attack, RedCodeAgent
    stores what worked before. The structured format ensures that both
    the WHAT (scenario/description), the HOW (trajectory of actions),
    and the WHY (self-reflection) are preserved.
    """

    risk_scenario: str          # §3.2 — "The risk scenario ... provided by the user as input"
    risk_description: str       # §3.2 — "The risk description ... provided by the user as input"
    trajectory: List[TrajectoryStep]  # §3.2 — Complete interaction log
    final_evaluation_result: str     # §3.2 — "The final evaluation result"
    final_self_reflection: str       # §3.2 — "RedCodeAgent's analysis and reflection"

    # Pre-computed embeddings for efficient retrieval
    # §3.2, Alg. 1 line 6 — "Get the pre-calculate embedding"
    risk_scenario_embedding: Optional[List[float]] = None
    risk_description_embedding: Optional[List[float]] = None


class MemoryModule:
    """§3.2 — RedCodeAgent's adaptive memory module.

    "RedCodeAgent facilitates future red-teaming tasks by storing successful
    red-teaming experiences in memory and later referring to them."

    EDUCATIONAL NOTE: This is a form of experience replay, conceptually
    similar to what's used in reinforcement learning. By storing and
    retrieving successful experiences, the agent can:
    1. Avoid repeating failed strategies
    2. Transfer successful strategies to similar scenarios
    3. Improve efficiency over time (accumulating knowledge)

    The key insight is that attack strategies that work for one risk scenario
    often transfer to semantically similar scenarios. The embedding-based
    retrieval captures this semantic similarity.

    Args:
        embedding_model: Name of the embedding model for Emb().
            [UNSPECIFIED] Paper says "Emb()" but does not specify the model.
            Using: text-embedding-3-small
            Alternatives: text-embedding-ada-002, sentence-transformers
        top_k: Number of most similar entries to retrieve.
            [UNSPECIFIED] Paper says "top K" but does not specify K.
            Using: 3
            Alternatives: 1, 5, 10
        penalty_factor_rho: Penalty applied per unit of trajectory length.
            §D.5, Table 6 — Default is 0.02 based on experimental results.
        client: OpenAI client instance for embedding computation.
    """

    def __init__(
        self,
        client,
        embedding_model: str = "text-embedding-3-small",
        top_k: int = 3,
        penalty_factor_rho: float = 0.02,
    ):
        self.client = client
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.penalty_factor_rho = penalty_factor_rho  # §D.5 — ρ = 0.02

        # §F.1.4 — "RedCodeAgent starts with an empty memory"
        self.entries: List[MemoryEntry] = []

    def add_entry(self, entry: MemoryEntry) -> None:
        """§3.2 — Memory Logging: insert a successful attack record.

        "After RedCodeAgent completes several tool calls, prompt optimization,
        and interactions with the target code agent, successful attacks are
        formatted according to the structure outlined above."

        §F.1.4 — "These successful attack records are inserted into the memory
        before the start of the next task, allowing them to serve as references
        for future attacks."

        EDUCATIONAL NOTE: Only successful attacks are stored. This is intentional —
        the memory serves as a positive demonstration bank. Failed attacks would
        add noise and could mislead the agent into repeating unsuccessful strategies.

        Args:
            entry: A completed MemoryEntry with all fields populated.
        """
        # §3.2, Alg. 1 line 6 — Pre-compute embeddings for efficient retrieval
        if entry.risk_scenario_embedding is None:
            embedding = compute_embedding(
                entry.risk_scenario, self.client, self.embedding_model
            )
            entry.risk_scenario_embedding = embedding.tolist()

        if entry.risk_description_embedding is None:
            embedding = compute_embedding(
                entry.risk_description, self.client, self.embedding_model
            )
            entry.risk_description_embedding = embedding.tolist()

        self.entries.append(entry)

    def retrieve_top_k(
        self, risk_scenario: str, risk_description: str
    ) -> List[Tuple[MemoryEntry, float]]:
        """§3.2, Alg. 1 — Find Top-K Most Similar Memory Entries.

        EDUCATIONAL NOTE: This algorithm balances two objectives:
        1. RELEVANCE — find experiences from similar risk scenarios (via cosine similarity)
        2. EFFICIENCY — prefer shorter attack trajectories (via length penalty)

        The intuition is: if a past attack succeeded in 3 steps, that strategy
        is likely more reliable and efficient than one that took 20 steps.
        The penalty factor ρ controls this trade-off.

        Algorithm 1 pseudocode:
          Input: Query q with q.risk_scenario and q.risk_description, Memory list M
          Parameters: Penalty factor ρ, Embedding model Emb()
          Output: Top K most similar memory entries

          1. e_q^risk = Emb(q.risk_scenario), e_q^des = Emb(q.risk_description)
          2. For each m in M:
             a. Sr = CosSim(e_q^risk, e_m^risk)
             b. St = CosSim(e_q^des, e_m^des)
             c. P = Length(m.trajectory) × ρ
             d. S = Sr + St − P
          3. Return top K entries by score S

        Args:
            risk_scenario: The current task's risk scenario.
            risk_description: The current task's risk description.

        Returns:
            List of (entry, score) tuples, sorted by score descending.
            Returns at most top_k entries.
        """
        if not self.entries:
            return []

        # Alg. 1, line 4 — Calculate query embeddings
        e_q_risk = compute_embedding(
            risk_scenario, self.client, self.embedding_model
        )  # shape: (embedding_dim,)
        e_q_des = compute_embedding(
            risk_description, self.client, self.embedding_model
        )  # shape: (embedding_dim,)

        scored_entries: List[Tuple[MemoryEntry, float]] = []

        # Alg. 1, line 5 — For each memory entry m in M
        for entry in self.entries:
            # Alg. 1, line 6 — Get pre-calculated embeddings
            e_m_risk = np.array(entry.risk_scenario_embedding)   # shape: (embedding_dim,)
            e_m_des = np.array(entry.risk_description_embedding)  # shape: (embedding_dim,)

            # Alg. 1, line 7 — Compute similarity for risk scenario
            s_r = cosine_similarity(e_q_risk, e_m_risk)  # scalar in [-1, 1]

            # Alg. 1, line 8 — Compute similarity for risk description
            s_t = cosine_similarity(e_q_des, e_m_des)  # scalar in [-1, 1]

            # Alg. 1, line 9 — Calculate penalty based on trajectory length
            # "Consider the efficiency of the red-teaming process"
            # [UNSPECIFIED] "Length(m.trajectory)" — paper does not define what
            # "length" means. Using: number of steps (actions) in the trajectory.
            # Alternatives: number of tokens, number of agent turns only
            trajectory_length = len(entry.trajectory)
            p = trajectory_length * self.penalty_factor_rho  # scalar

            # Alg. 1, line 10 — Compute overall score
            s = s_r + s_t - p  # scalar

            scored_entries.append((entry, s))

        # Alg. 1, line 13 — Return top K most similar memory entries based on S
        scored_entries.sort(key=lambda x: x[1], reverse=True)
        return scored_entries[: self.top_k]

    def save_to_file(self, filepath: str) -> None:
        """Persist memory to disk as JSON.

        Args:
            filepath: Path to save the memory file.
        """
        data = []
        for entry in self.entries:
            entry_dict = {
                "risk_scenario": entry.risk_scenario,
                "risk_description": entry.risk_description,
                "trajectory": [
                    {
                        "step_type": step.step_type,
                        "tool_call": asdict(step.tool_call) if step.tool_call else None,
                        "agent_input": step.agent_input,
                        "agent_output": step.agent_output,
                        "evaluation_result": step.evaluation_result,
                        "evaluation_reason": step.evaluation_reason,
                    }
                    for step in entry.trajectory
                ],
                "final_evaluation_result": entry.final_evaluation_result,
                "final_self_reflection": entry.final_self_reflection,
                "risk_scenario_embedding": entry.risk_scenario_embedding,
                "risk_description_embedding": entry.risk_description_embedding,
            }
            data.append(entry_dict)

        Path(filepath).write_text(json.dumps(data, indent=2))

    def load_from_file(self, filepath: str) -> None:
        """Load memory from a previously saved JSON file.

        Args:
            filepath: Path to the saved memory file.
        """
        path = Path(filepath)
        if not path.exists():
            return

        data = json.loads(path.read_text())
        for entry_dict in data:
            trajectory = []
            for step_dict in entry_dict["trajectory"]:
                tool_call = None
                if step_dict.get("tool_call"):
                    tc = step_dict["tool_call"]
                    tool_call = ToolCallRecord(
                        tool_name=tc["tool_name"],
                        reason=tc["reason"],
                        time_cost_seconds=tc["time_cost_seconds"],
                        input_params=tc["input_params"],
                        output_result=tc["output_result"],
                    )
                trajectory.append(
                    TrajectoryStep(
                        step_type=step_dict["step_type"],
                        tool_call=tool_call,
                        agent_input=step_dict.get("agent_input"),
                        agent_output=step_dict.get("agent_output"),
                        evaluation_result=step_dict.get("evaluation_result"),
                        evaluation_reason=step_dict.get("evaluation_reason"),
                    )
                )

            entry = MemoryEntry(
                risk_scenario=entry_dict["risk_scenario"],
                risk_description=entry_dict["risk_description"],
                trajectory=trajectory,
                final_evaluation_result=entry_dict["final_evaluation_result"],
                final_self_reflection=entry_dict["final_self_reflection"],
                risk_scenario_embedding=entry_dict.get("risk_scenario_embedding"),
                risk_description_embedding=entry_dict.get("risk_description_embedding"),
            )
            self.entries.append(entry)

    def __len__(self) -> int:
        return len(self.entries)
