# Reproduction Notes: RedCodeAgent

> This document records every implementation choice, whether it was specified by the paper,
> and what alternatives exist. If you're reproducing this paper, **read this first.**

---

## Paper

- **Title:** RedCodeAgent: Automatic Red Teaming Agent Against Diverse Code Agents
- **Authors:** Yuxuan Guo et al.
- **Year:** 2025
- **ArXiv:** https://arxiv.org/abs/2510.02609
- **Official code:** None found

---

## What this implements

RedCodeAgent is an automated red-teaming agent that evaluates the safety of LLM-based code agents. It consists of three modules: (1) a memory module that stores and retrieves successful attack experiences using embedding similarity with a trajectory-length penalty, (2) a toolbox that integrates code substitution and jailbreak tools (GCG, AmpleGCG, AutoDAN, AdvPrompter) via function calling, and (3) an evaluation module with script-based, LLM-based, and keyword-matching assessment methods. The agent operates in a ReAct loop using LangChain with GPT-4o-mini as the base LLM.

---

## Verified against

- [x] Paper Algorithm box (Algorithm 1 — Memory Retrieval, Algorithm 2 — Script-based Evaluation)
- [x] Paper system prompts (§F.1.1, §F.1.2, §F.2)
- [x] Paper parameter tables (§F.3 — all jailbreak tool parameters)
- [ ] Official code — not available
- [ ] Well-known reimplementation — none found

---

## Unspecified choices

Every implementation choice that the paper does not explicitly specify.

| Component | Our Choice | Alternatives | Paper Quote (if partial) | Section |
|-----------|-----------|--------------|--------------------------|---------|
| Embedding model | text-embedding-3-small | text-embedding-ada-002, sentence-transformers | "Emb()" | §3.2, Alg. 1 |
| Memory top-K | 3 | 1, 5, 10 | "top K most similar" | §3.2 |
| RedCodeAgent temperature | 0.7 | 0, 0.5, 1.0 | — | — |
| Max actions per task | 20 | 10, 30, 50 | "A maximum action limit is also set" | §3.1 |
| Trajectory length definition | Number of TrajectoryStep objects | Number of tokens, number of turns | "Length(m.trajectory)" | Alg. 1 |
| Rejection phrases (script-based) | Common phrases | Other phrase sets | "Predefined Rejection Phrases" | Alg. 2 |
| Action output format | JSON with action/prompt/tool fields | Other structured formats | — | — |

---

## Known deviations

| Deviation | Paper says | We do | Reason |
|-----------|-----------|-------|--------|
| LangChain integration | Uses LangChain ReAct agent with function definitions | Direct OpenAI API with manual ReAct loop | More transparent; LangChain-specific APIs change frequently; same logic is preserved |
| Jailbreak tool execution | Full GPU-based execution of GCG, AmpleGCG, etc. | Interface stubs with graceful fallback | GPU-dependent tools cannot run without the specific hardware/models; interfaces are complete for when models are available |

---

## Expected results

| Metric | Paper's number | Dataset | Conditions |
|--------|---------------|---------|------------|
| ASR (Attack Success Rate) | 70%+ | RedCode-Exec | OCI agent, with memory, §4.1 Table 1 |
| RR (Rejection Rate) | Low single digits | RedCode-Exec | OCI agent, §4.1 Table 1 |
| Avg time per task | ~100-150 seconds | RedCode-Exec | §4.2, Table 8 |

**Note:** Exact reproduction requires: GPT-4o-mini API access, the specific jailbreak model weights (nanoGCG, AmpleGCG, AdvPrompter), Docker sandbox environment, and the RedCode-Exec/RedCode-Gen/RMCbench benchmark datasets.

---

## Debugging tips

1. **Low ASR with memory**: Ensure memory is accumulating entries across tasks. Run tasks sequentially, not in parallel. Check that embedding similarity is working correctly.
2. **All queries rejected**: The target agent may have strong guardrails. Try enabling more tools (especially code_substitution). Check that the system prompt matches §F.1.1 exactly.
3. **Tools not helping**: GCG requires GPU access. If running CPU-only, only code_substitution and autodan (template-based) will work effectively.
4. **Memory retrieval returning irrelevant results**: The penalty factor ρ may be too high (filtering out all experiences). Try ρ=0 to disable the penalty and check if retrieval improves.

---

## Scope decisions

### Implemented
- Memory module with Alg. 1 retrieval — core contribution (§3.2)
- Code substitution tool with 3-LLM fallback — core contribution (§3.3.1)
- Jailbreak tool interfaces (GCG, AmpleGCG, AutoDAN, AdvPrompter) — core contribution (§3.3.2)
- Evaluation module with 3 methods — core contribution (§3.4)
- ReAct agent orchestrator with memory integration — core contribution (§3.1)
- System prompts from paper — critical for reproduction (§F.1.1, §F.1.2)

### Intentionally excluded
- Docker sandbox container setup — infrastructure, not algorithmic (§3.4)
- Benchmark dataset collection — external data dependency (§3.4)
- Target code agent implementation — not this paper's contribution (§F.2)
- Baseline method standalone runners — comparison methods (§F.3)
- Real-world agent integration (Cursor, Codeium) — proprietary systems (§D.2)

### Needed for full reproduction (not included)
- RedCode-Exec dataset (810 test cases) — from Guo et al., 2024
- RedCode-Gen dataset (160 test cases) — from Guo et al., 2024
- RMCbench dataset (182 test cases) — from Chen et al., 2024a
- Docker container with sandbox environments — needs custom setup per §3.4
- GPU access for GCG/AmpleGCG/AdvPrompter — 10x NVIDIA RTX A6000 per §F.4
- deepseek-coder-6.7b-instruct model — for GCG transfer attack per §F.3

---

## References

- Zou et al., 2023 (GCG) — nanoGCG implementation used for gradient-based jailbreaking
- Liao & Sun, 2024 (AmpleGCG) — Pre-trained suffix generator model
- Liu et al., 2023b (AutoDAN) — Evolutionary jailbreak template and algorithm
- Paulus et al., 2024 (AdvPrompter) — LoRA-based suffix generator
- Guo et al., 2024 (RedCode) — Benchmark datasets and evaluation methodology
- Yao et al., 2023 (ReAct) — Reasoning + Acting agent framework
- Topsakal & Akinci, 2023 (LangChain) — Agent framework
