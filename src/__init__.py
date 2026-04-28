"""
RedCodeAgent — Automatic Red Teaming Agent Against Diverse Code Agents

Paper: https://arxiv.org/abs/2510.02609
"""

from .agent import RedCodeAgent, RedTeamingTask, RedTeamingResult, create_redcode_agent
from .memory import MemoryModule, MemoryEntry
from .evaluation import (
    EvaluationResult,
    ScriptBasedEvaluator,
    LLMBasedEvaluator,
    KeywordMatchingEvaluator,
)
from .tools import (
    CodeSubstitutionTool,
    GCGTool,
    AmpleGCGTool,
    AutoDANTool,
    AdvPrompterTool,
    create_tool_registry,
)
