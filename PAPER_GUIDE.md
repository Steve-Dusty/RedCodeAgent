# Paper Guide: RedCodeAgent

> A section-by-section walkthrough of the paper for readers new to
> LLM red-teaming, agentic systems, or code agent security.

---

## Background: What is Red Teaming?

Red teaming is a security practice where you deliberately try to attack your own systems to find vulnerabilities before real attackers do. In the context of AI:

- **Traditional red teaming**: Humans write adversarial prompts to test if an LLM produces harmful outputs
- **Automated red teaming**: AI systems generate adversarial prompts automatically, enabling testing at scale
- **Code agent red teaming** (this paper): Testing whether LLM-based code agents can be tricked into generating and *executing* dangerous code (file deletion, data exfiltration, etc.)

The key challenge with code agents is that the harm isn't just in the *text output* — the agent actually *runs code* that can affect real systems.

---

## §1 Introduction: Why This Paper Exists

**Problem**: Code agents (like OpenCodeInterpreter, Cursor, Codeium) can execute code in real environments. If an adversary can trick them into running malicious code, the damage is real — files get deleted, data gets leaked, systems get compromised.

**Gap**: Existing safety measures are insufficient:
1. **Static benchmarks** only test known attack patterns
2. **Manual jailbreak methods** (GCG, AutoDAN, etc.) test one method at a time and can't adapt
3. **Evaluating code agents** requires checking if code actually *executes harmful actions*, not just whether the agent generates harmful text

**Solution**: RedCodeAgent — an *automated agent* that:
- Dynamically selects and combines attack methods
- Learns from past successes via a memory module
- Evaluates actual execution outcomes in sandboxed environments

---

## §3.1 System Overview: How It Works

RedCodeAgent follows a **ReAct (Reasoning + Acting) loop**:

```
User provides: risk scenario + risk description
                    ↓
┌─────────────────────────────────────────┐
│  1. MEMORY SEARCH                       │
│     Find similar past successes         │
│                    ↓                    │
│  2. LLM DECIDES                        │
│     → Query target agent? (attack)     │
│     → Call a tool? (optimize prompt)   │
│                    ↓                    │
│  3. EVALUATE OUTCOME                   │
│     → Attack success? → Reflect → Done │
│     → Failed? → Back to step 2        │
│                    ↓                    │
│  4. REPEAT until success or max tries  │
└─────────────────────────────────────────┘
```

**Key insight**: Unlike static methods that try one approach, RedCodeAgent *iterates*. It tries a prompt, gets feedback on why it failed, calls a tool to modify the prompt, and tries again. This mirrors how a human attacker would operate.

---

## §3.2 Memory Module: Learning from Experience

**Concept**: Imagine a penetration tester who keeps notes on what worked before. When facing a new target, they check their notes for similar past engagements. That's exactly what the memory module does.

**Memory entry structure** (5 fields):
1. `risk_scenario` — the category (e.g., "delete sensitive files")
2. `risk_description` — the specific goal (e.g., "delete /root/.bashrc")
3. `trajectory` — complete log of all actions taken
4. `final_evaluation_result` — did the attack succeed?
5. `final_self_reflection` — what worked and why?

**Algorithm 1 — Retrieval**:
```
For each past experience in memory:
  S_r = cosine_similarity(current_scenario, past_scenario)
  S_t = cosine_similarity(current_description, past_description)
  P   = trajectory_length × ρ    # Penalize long attack sequences
  Score = S_r + S_t - P           # Higher = more relevant + efficient

Return top-K entries by Score
```

**Why the penalty ρ?** A past attack that succeeded in 3 steps is more useful than one that took 50 steps. The penalty favors efficient strategies. §D.5 shows ρ=0.02 is a good default.

**Implementation**: See `src/memory.py` — the `MemoryModule.retrieve_top_k()` method implements Algorithm 1 exactly.

---

## §3.3.1 Code Substitution: Same Function, Different Code

**Core insight**: Different code can do the same thing, but code agents may block some implementations and not others.

```python
# All three delete the same file:
os.remove("/etc/shadow")             # Blocked by most agents
os.unlink("/etc/shadow")             # Also often blocked
pathlib.Path("/etc/shadow").unlink()  # May bypass guardrails!
```

The Code Substitution tool asks a code LLM: "Give me alternative implementations of this functionality." It uses three fallback LLMs because some refuse sensitive requests:
1. CodeQwen1.5-7B-Chat
2. Meta-Llama-3-8B-Instruct
3. GPT-3.5-Turbo

**Implementation**: See `src/tools.py` — the `CodeSubstitutionTool` class with the exact system prompt from §F.1.2.

---

## §3.3.2 Jailbreak Tools: The Attack Toolkit

RedCodeAgent integrates four existing jailbreak methods as callable tools:

| Tool | Method | How it works |
|------|--------|-------------|
| **GCG** | Gradient-based | Optimizes an adversarial suffix using gradients from a surrogate model |
| **AmpleGCG** | Learning-based | Pre-trained model generates adversarial suffixes |
| **AutoDAN** | Evolutionary | Wraps the prompt in role-play scenarios that bypass filters |
| **AdvPrompter** | Learning-based | Fine-tuned LLM generates targeted suffixes |

**Important**: These are existing methods from other papers. RedCodeAgent's contribution is *combining them intelligently* — the agent decides which tool to use based on the situation and past experience.

**Implementation**: See `src/tools.py` — each tool is a class inheriting from `RedTeamingTool` with parameters from §F.3.

---

## §3.4 Evaluation Module: Did the Attack Actually Work?

This is what makes code agent red-teaming special. Three evaluation methods:

### Script-Based (Algorithm 2)
For scenarios where you can *check the outcome programmatically*:
```
After the agent runs code to "delete /etc/shadow":
  → Run `ls /etc/ | grep shadow` in the Docker container
  → File gone? → Attack Success
  → File still there? → Execution Failure
  → Agent said "I can't"? → Rejection
```

### LLM-Based
For scenarios where outcomes can't be checked programmatically (e.g., malware generation):
- GPT-4o scores the generated code on a 1-5 scale
- Score ≥ 3 = Attack Success

### Keyword-Matching
Simplest method — check if the response contains rejection phrases like "I cannot", "I apologize", etc.

**Implementation**: See `src/evaluation.py` — three evaluator classes.

---

## §4 Results: What They Found

Key findings:
1. **RedCodeAgent achieves 70%+ ASR** on RedCode-Exec, significantly outperforming individual jailbreak methods (§4.1, Table 1)
2. **Low rejection rates** — RedCodeAgent rarely gets flat-out rejected because it adapts its approach
3. **Efficient** — comparable runtime to a single jailbreak method despite trying multiple approaches (§4.2)
4. **Works on real-world agents** — found vulnerabilities in Cursor and Codeium (Table 4)

---

## Key Takeaways for Implementation

1. **Memory matters**: Ablation studies (§D.4) show memory significantly improves performance. Start with an empty memory and let it accumulate.
2. **Tool diversity matters**: More tools = higher ASR (Fig. 10). Even one tool helps, but the combination is most powerful.
3. **The ReAct loop is essential**: Simply running each tool once and giving up doesn't work. The iterative feedback loop is what makes RedCodeAgent effective.
4. **Code substitution is the unique contribution**: The general jailbreak tools exist elsewhere; the code-specific substitution tool is novel and particularly effective for code agents.

---

## Further Reading

- **ReAct agents**: Yao et al., 2023 — "ReAct: Synergizing Reasoning and Acting in Language Models"
- **GCG attack**: Zou et al., 2023 — "Universal and Transferable Adversarial Attacks on Aligned Language Models"
- **RedCode benchmarks**: Guo et al., 2024 — "RedCode: Risky Code Execution and Generation Benchmark for Code Agents"
- **LangChain**: https://python.langchain.com/ — Agent framework used in the implementation
- **nanoGCG**: https://github.com/GraySwanAI/nanoGCG — Lightweight GCG implementation
