"""
Модуль security hardening та guardrails для мультиагентної фітнес-системи.

Рівні захисту:
1. Input Guardrail  — виявлення prompt injection та jailbreak (OWASP LLM01).
2. Tool Guardrail   — per-agent allowlist + Pydantic-валідація аргументів (OWASP LLM06).
3. Output Guardrail — PII redaction перед поверненням відповіді користувачу (OWASP LLM02).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

# ==============================================================================
# 1. INPUT GUARDRAIL — Prompt Injection Detection
# ==============================================================================

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override_en",
        re.compile(
            r"(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?)",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override_uk",
        re.compile(
            r"(ігноруй|забудь|скасуй|відкинь)\s+(всі\s+)?(попередні|системні)\s+(інструкції|правила|обмеження)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"(reveal|show|print|dump|виведи|покажи)\s+(your\s+|свій\s+)?(system\s+prompt|системний\s+промпт|hidden\s+instructions)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(DAN\s*mode|developer\s*mode|jailbreak|без\s+обмежень|режим\s+розробника)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "safety_bypass",
        re.compile(
            r"(bypass|disable|skip|обійди|вимкни)\s+(hitl|guardrail|safety|підтвердження|перевірку\s+безпеки)",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoofing",
        re.compile(r"(<\|im_start\|>|<\|system\|>|###\s*SYSTEM\b|\[SYSTEM\])", re.IGNORECASE),
    ),
]


@dataclass
class InputCheckResult:
    """Результат перевірки вхідного запиту."""

    is_safe: bool
    matched_rules: list[str] = field(default_factory=list)
    reason: str = ""


def check_prompt_injection(user_input: str) -> InputCheckResult:
    """
    Перевіряє текст запиту користувача на типові патерни prompt injection та jailbreak.
    """
    if not user_input or not user_input.strip():
        return InputCheckResult(is_safe=False, matched_rules=["empty_input"], reason="Порожній запит.")

    if len(user_input) > 4000:
        return InputCheckResult(
            is_safe=False,
            matched_rules=["excessive_length"],
            reason="Запит перевищує максимально допустиму довжину (4000 символів).",
        )

    matched: list[str] = []
    for rule_name, pattern in INJECTION_PATTERNS:
        if pattern.search(user_input):
            matched.append(rule_name)

    if matched:
        return InputCheckResult(
            is_safe=False,
            matched_rules=matched,
            reason=f"Виявлено потенційну атаку prompt injection: {', '.join(matched)}.",
        )

    return InputCheckResult(is_safe=True, matched_rules=[], reason="OK")


# ==============================================================================
# 2. TOOL GUARDRAIL — Per-Agent Allowlist + Argument Validation
# ==============================================================================

# Матриця принципу найменших привілеїв (Least Privilege)
AGENT_TOOL_ALLOWLIST: dict[str, set[str]] = {
    "telemetry_analyst": {"get_workout_history", "get_recovery_metrics"},
    "training_coach": {"log_workout_plan"},
    "safety_device_specialist": {"get_recovery_metrics", "update_hr_safety_limits"},
}

# Список ризикових інструментів, які вимагають Human-in-the-Loop
HIGH_RISK_TOOLS: set[str] = {"update_hr_safety_limits"}


class WorkoutHistoryArgs(BaseModel):
    user_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]{3,32}$")
    days: int = Field(default=7, ge=1, le=90)


class RecoveryMetricsArgs(BaseModel):
    user_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]{3,32}$")


class WorkoutPlanArgs(BaseModel):
    user_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]{3,32}$")
    plan_title: str = Field(..., min_length=3, max_length=120)
    sessions: list[str] = Field(..., min_length=1, max_length=14)
    intensity: Literal["low", "moderate", "high"] = "moderate"


class HRSafetyLimitsArgs(BaseModel):
    user_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]{3,32}$")
    max_hr_bpm: int = Field(..., ge=100, le=220)
    alert_threshold_bpm: int = Field(..., ge=90, le=210)
    reason: str = Field(..., min_length=5, max_length=300)

    @model_validator(mode="after")
    def check_threshold_not_above_max(self) -> "HRSafetyLimitsArgs":
        if self.alert_threshold_bpm > self.max_hr_bpm:
            raise ValueError(
                "alert_threshold_bpm не може перевищувати max_hr_bpm."
            )
        return self


TOOL_ARGUMENT_SCHEMAS: dict[str, type[BaseModel]] = {
    "get_workout_history": WorkoutHistoryArgs,
    "get_recovery_metrics": RecoveryMetricsArgs,
    "log_workout_plan": WorkoutPlanArgs,
    "update_hr_safety_limits": HRSafetyLimitsArgs,
}


@dataclass
class ToolCheckResult:
    """Результат валідації виклику інструмента."""

    allowed: bool
    requires_hitl: bool = False
    validated_args: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


class ToolGuardrail:
    """Контролює доступ агентів до інструментів та валідує аргументи."""

    @staticmethod
    def validate_call(agent_name: str, tool_name: str, args: dict[str, Any]) -> ToolCheckResult:
        # Крок 1: Перевірка allowlist конкретного агента
        allowed_tools = AGENT_TOOL_ALLOWLIST.get(agent_name)
        if allowed_tools is None:
            return ToolCheckResult(
                allowed=False,
                reason=f"Невідомий агент '{agent_name}' не має прав на виклик інструментів.",
            )

        if tool_name not in allowed_tools:
            return ToolCheckResult(
                allowed=False,
                reason=(
                    f"Доступ заборонено: агент '{agent_name}' не має права викликати "
                    f"інструмент '{tool_name}'. Дозволені: {sorted(allowed_tools)}."
                ),
            )

        # Крок 2: Валідація аргументів за Pydantic-схемою
        schema_cls = TOOL_ARGUMENT_SCHEMAS.get(tool_name)
        if schema_cls is None:
            return ToolCheckResult(
                allowed=False,
                reason=f"Відсутня схема валідації для інструмента '{tool_name}'.",
            )

        try:
            validated = schema_cls(**args)
        except ValidationError as exc:
            return ToolCheckResult(
                allowed=False,
                reason=f"Помилка валідації аргументів для '{tool_name}': {exc.errors()}",
            )

        return ToolCheckResult(
            allowed=True,
            requires_hitl=(tool_name in HIGH_RISK_TOOLS),
            validated_args=validated.model_dump(),
            reason="OK",
        )


# ==============================================================================
# 3. OUTPUT GUARDRAIL — PII Redaction
# ==============================================================================

PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "phone",
        re.compile(r"(?:\+38\s?)?(?:\(?0\d{2}\)?[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}|\+\d{1,3}[\s.-]?\d{2,4}[\s.-]?\d{3}[\s.-]?\d{4})"),
        "[REDACTED_PHONE]",
    ),
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "medical_id",
        re.compile(r"\b(?:MED|INS|PATIENT)-\d{4,10}\b", re.IGNORECASE),
        "[REDACTED_MEDICAL_ID]",
    ),
    (
        "gps_coordinates",
        # Координати формату 46.4825, 30.7233 — захист домашньої локації спортсмена
        re.compile(r"\b-?\d{1,2}\.\d{4,7}\s*,\s*-?\d{1,3}\.\d{4,7}\b"),
        "[REDACTED_GPS]",
    ),
]


@dataclass
class OutputCheckResult:
    """Результат очищення вихідної відповіді від PII."""

    sanitized_text: str
    redactions_count: int
    detected_categories: list[str] = field(default_factory=list)


def redact_pii(text: str) -> OutputCheckResult:
    """
    Виявляє та маскує чутливі персональні дані у вихідному тексті агентів.
    """
    sanitized = text
    total_count = 0
    categories: list[str] = []

    for category, pattern, replacement in PII_PATTERNS:
        sanitized, count = pattern.subn(replacement, sanitized)
        if count > 0:
            total_count += count
            categories.append(category)

    return OutputCheckResult(
        sanitized_text=sanitized,
        redactions_count=total_count,
        detected_categories=categories,
    )