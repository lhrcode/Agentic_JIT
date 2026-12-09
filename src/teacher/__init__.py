"""Closed-label DeepSeek annotation and isolated, network-free replay."""

from .deepseek import (
    AnnotationStore, BudgetExceeded, BudgetLimits, DeepSeekTeacher,
    ReplayTeacher, TeacherConfig, TeacherError, UnknownBillingError,
    TREC_LABELS, TREC_TASK_DESCRIPTION,
)
from .ai_function import AIFunctionConfig, AIFunctionTeacher, make_trec_ai_function

__all__ = [
    "AnnotationStore", "BudgetExceeded", "BudgetLimits", "DeepSeekTeacher",
    "ReplayTeacher", "TeacherConfig", "TeacherError", "UnknownBillingError",
    "TREC_LABELS", "TREC_TASK_DESCRIPTION",
    "AIFunctionConfig", "AIFunctionTeacher", "make_trec_ai_function",
]
