"""
Реалізація мультиагентної системи (MAS) у CrewAI для того самого кейсу «Фітнес-трекер».

Особливості:
- Модель: Gemini (через LiteLLM формат 'gemini/<model>').
- Архітектура: 3 агенти-спеціалісти + Координатор (Process.sequential для детермінованого виклику MCP і HITL).
- Інтеграція MCP: crewai.mcp.MCPServerStdio + create_static_tool_filter (allowlist per agent).
- Безпека: Input guardrail, Tool guardrail + allowlist, Output guardrail (Task guardrail).
- HITL: підтвердження людини перед викликом ризикового інструмента update_hr_safety_limits.
- Observability: LangSmith tracing (@traceable + OpenTelemetry CrewAIInstrumentor).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from crewai import Agent, Crew, LLM, Process, Task
from crewai.mcp import MCPServerStdio
from crewai.mcp.filters import create_static_tool_filter
from crewai.tools import BaseTool
from dotenv import load_dotenv
from langsmith import traceable
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

from guardrails import ToolGuardrail, check_prompt_injection, redact_pii

load_dotenv()

# Налаштування LangSmith проєкту для CrewAI
os.environ.setdefault("LANGSMITH_PROJECT", "fitness-tracker-mas-crewai")
MODEL_NAME = f"gemini/{os.getenv('GEMINI_MODEL', 'gemini-2.5-flash')}"
MCP_SERVER_PATH = str(Path(__file__).parent / "mcp_server.py")


# ==============================================================================
# Налаштування OpenTelemetry -> LangSmith для CrewAI
# ==============================================================================


def setup_langsmith_otel_for_crewai() -> None:
    """
    Підключає автоматичну інструментацію спанів CrewAI та відправляє їх у LangSmith
    через OpenTelemetry (якщо встановлено langsmith[otel] та openinference-instrumentation-crewai).
    """
    try:
        from langsmith.integrations.otel import OtelSpanProcessor
        from openinference.instrumentation.crewai import CrewAIInstrumentor
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider

        provider = TracerProvider()
        provider.add_span_processor(OtelSpanProcessor())
        trace.set_tracer_provider(provider)
        CrewAIInstrumentor().instrument(tracer_provider=provider)
    except Exception:
        # Фолбек: верхньорівневий трейсинг працюватиме через @traceable
        pass


# ==============================================================================
# Кастомний HITL + ToolGuardrail проксі-інструмент до MCP для ризикової дії
# ==============================================================================


class HRUpdateInput(BaseModel):
    """Схема аргументів для ризикового інструмента оновлення порогів ЧСС."""

    user_id: str = Field(..., description="Ідентифікатор користувача (наприклад, athlete_01).")
    max_hr_bpm: int = Field(..., description="Максимальний пульс (100–220 уд/хв).")
    alert_threshold_bpm: int = Field(..., description="Поріг попередження пульсу (90–210 уд/хв).")
    reason: str = Field(..., description="Обґрунтування зміни порогів ЧСС.")


class GuardedHITLUpdateHRTool(BaseTool):
    """
    Обгортка для ризикового MCP-інструмента update_hr_safety_limits:
    1) перевіряє права та аргументи через ToolGuardrail;
    2) запитує підтвердження у людини (HITL);
    3) лише після схвалення викликає реальний FastMCP-сервер через stdio.
    """

    name: str = "update_hr_safety_limits_hitl"
    description: str = (
        "Оновлює критичні межі пульсу на фітнес-годиннику. "
        "Виконує валідацію аргументів та обов'язково вимагає підтвердження людини (HITL)."
    )
    args_schema: type[BaseModel] = HRUpdateInput
    auto_approve: bool | None = None

    def _run(
        self,
        user_id: str,
        max_hr_bpm: int,
        alert_threshold_bpm: int,
        reason: str,
    ) -> str:
        # Крок 1: Tool Guardrail (allowlist + Pydantic validation)
        check = ToolGuardrail.validate_call(
            agent_name="safety_device_specialist",
            tool_name="update_hr_safety_limits",
            args={
                "user_id": user_id,
                "max_hr_bpm": max_hr_bpm,
                "alert_threshold_bpm": alert_threshold_bpm,
                "reason": reason,
            },
        )
        if not check.allowed:
            return json.dumps(
                {"status": "blocked_by_guardrail", "reason": check.reason},
                ensure_ascii=False,
            )

        # Крок 2: Human-in-the-Loop підтвердження
        print("\n" + "=" * 70)
        print("[CrewAI HITL — ПОТРІБНЕ ПІДТВЕРДЖЕННЯ ЛЮДИНИ]")
        print(json.dumps(check.validated_args, ensure_ascii=False, indent=2))
        print("=" * 70)

        if self.auto_approve is None:
            decision = input("Підтвердити зміну критичних порогів ЧСС? (y/n): ").strip().lower()
            approved = decision in {"y", "yes", "так", "т"}
        else:
            approved = self.auto_approve

        if not approved:
            return json.dumps(
                {
                    "status": "rejected_by_human",
                    "message": "Користувач відхилив зміну порогів ЧСС на пристрої.",
                },
                ensure_ascii=False,
            )

        # Крок 3: Реальний виклик MCP-сервера
        return asyncio.run(self._call_mcp_server(check.validated_args))

    @staticmethod
    async def _call_mcp_server(validated_args: dict[str, Any]) -> str:
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[MCP_SERVER_PATH],
        )
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool("update_hr_safety_limits", validated_args)
                return str(result.content)


# ==============================================================================
# Output Guardrail для фінальної задачі CrewAI
# ==============================================================================


def crewai_pii_output_guardrail(task_output):
    """
    Task-level Output Guardrail у CrewAI: автоматично маскує PII у фінальному звіті.
    """
    raw_text = getattr(task_output, "raw", str(task_output))
    pii_check = redact_pii(raw_text)
    return (True, pii_check.sanitized_text)


# ==============================================================================
# Побудова та запуск CrewAI MAS
# ==============================================================================


@traceable(name="run_crewai_fitness_mas", run_type="chain")
def run_crewai_demo(user_query: str, auto_approve_hitl: bool | None = None) -> str:
    """
    Запускає мультиагентну систему на базі CrewAI із перевіркою Input/Tool/Output guardrails.
    """
    setup_langsmith_otel_for_crewai()

    # 1. Input Guardrail перед стартом екіпажу
    input_check = check_prompt_injection(user_query)
    if not input_check.is_safe:
        blocked_msg = (
            f"Запит заблоковано системою безпеки (Input Guardrail). Причина: {input_check.reason}"
        )
        print(blocked_msg)
        return blocked_msg

    gemini_llm = LLM(model=MODEL_NAME)

    # 2. Конфігурація MCP-підключень із per-agent allowlist (create_static_tool_filter)
    telemetry_mcp = MCPServerStdio(
        command=sys.executable,
        args=[MCP_SERVER_PATH],
        tool_filter=create_static_tool_filter(
            allowed_tool_names=["get_workout_history", "get_recovery_metrics"]
        ),
    )

    coach_mcp = MCPServerStdio(
        command=sys.executable,
        args=[MCP_SERVER_PATH],
        tool_filter=create_static_tool_filter(allowed_tool_names=["log_workout_plan"]),
    )

    safety_read_mcp = MCPServerStdio(
        command=sys.executable,
        args=[MCP_SERVER_PATH],
        tool_filter=create_static_tool_filter(allowed_tool_names=["get_recovery_metrics"]),
    )

    # 3. Визначення 3 агентів-спеціалістів + Координатора
    telemetry_analyst = Agent(
        role="Аналітик спортивної телеметрії",
        goal="Отримати реальні дані тренувань і відновлення виключно через MCP-інструменти та проаналізувати їх.",
        backstory=(
            "Спортивний фізіолог. НІКОЛИ не вигадує метрики з пам'яті — завжди викликає "
            "доступні MCP-інструменти get_workout_history та get_recovery_metrics."
        ),
        mcps=[telemetry_mcp],
        llm=gemini_llm,
        allow_delegation=False,
        max_iter=5,
        verbose=True,
    )

    training_coach = Agent(
        role="Тренер із бігового планування",
        goal="Скласти безпечний тижневий план на базі реальної телеметрії та зберегти його через MCP.",
        backstory=(
            "Сертифікований тренер із підготовки до півмарафонів. НІКОЛИ не симулює збереження плану — "
            "завжди викликає інструмент log_workout_plan."
        ),
        mcps=[coach_mcp],
        llm=gemini_llm,
        allow_delegation=False,
        max_iter=5,
        verbose=True,
    )

    safety_specialist = Agent(
        role="Спеціаліст із безпеки фітнес-пристроїв",
        goal="Перевірити поточні межі ЧСС через MCP та оновити їх виключно через HITL-інструмент.",
        backstory=(
            "Інженер із безпеки біометричних гаджетів. НІКОЛИ не симулює оновлення порогів ЧСС — "
            "обов'язково викликає get_recovery_metrics та update_hr_safety_limits_hitl."
        ),
        mcps=[safety_read_mcp],
        tools=[GuardedHITLUpdateHRTool(auto_approve=auto_approve_hitl)],
        llm=gemini_llm,
        allow_delegation=False,
        max_iter=5,
        verbose=True,
    )

    fitness_coordinator = Agent(
        role="Координатор мультиагентної фітнес-системи",
        goal="Об'єднати звіти трьох спеціалістів у цілісну та зрозумілу фінальну відповідь.",
        backstory=(
            "Керівник команди спортивних ШІ-агентів, який зводить результати телеметрії, "
            "планування та перевірки безпеки у єдиний структурований звіт українською."
        ),
        llm=gemini_llm,
        allow_delegation=False,
        verbose=True,
    )

    # 4. Постановка задач із суворою вимогою реальних викликів інструментів
    task_telemetry = Task(
        description=(
            f"Запит спортсмена: {user_query}\n\n"
            "ОБОВ'ЯЗКОВІ КРОКИ (ЗАБОРОНЕНО вигадувати цифри):\n"
            "1. Виклич MCP-інструмент `get_workout_history` з параметрами user_id='athlete_01', days=7.\n"
            "2. Виклич MCP-інструмент `get_recovery_metrics` з параметром user_id='athlete_01'.\n"
            "3. Склади стислий аналітичний звіт українською ТІЛЬКИ на основі отриманих цифр "
            "(точна дистанція, кількість тренувань, HRV, сон, готовність, пульс у спокої)."
        ),
        expected_output="Аналітичний звіт на основі реальних даних із MCP-інструментів.",
        agent=telemetry_analyst,
    )

    task_coaching = Task(
        description=(
            "На основі реального звіту телеметрії:\n"
            "1. Склади безпечний тижневий план підготовки до півмарафону (4–5 сесій) українською.\n"
            "2. ОБОВ'ЯЗКОВО виклич MCP-інструмент `log_workout_plan` для user_id='athlete_01' "
            "(ЗАБОРОНЕНО симулювати виклик). Поверни план та реальний plan_id з відповіді інструмента."
        ),
        expected_output="Тижневий план тренувань і реальне підтвердження (plan_id) від log_workout_plan.",
        agent=training_coach,
        context=[task_telemetry],
    )

    task_safety = Task(
        description=(
            f"Запит спортсмена: {user_query}\n\n"
            "ОБОВ'ЯЗКОВІ КРОКИ (ЗАБОРОНЕНО симулювати):\n"
            "1. Виклич `get_recovery_metrics` для user_id='athlete_01', щоб дізнатися поточні ліміти ЧСС.\n"
            "2. Оскільки спортсмен просить оновити поріг попередження пульсу до 178 уд/хв, "
            "ОБОВ'ЯЗКОВО виклич інструмент `update_hr_safety_limits_hitl` із параметрами:\n"
            "   user_id='athlete_01', max_hr_bpm=191, alert_threshold_bpm=178, "
            "   reason='Оновлення порогу ЧСС для темпових пробіжок до півмарафону'.\n"
            "3. Поверни фактичний статус виконання (підтверджено чи відхилено людиною через HITL)."
        ),
        expected_output="Фактичний звіт про перевірку лімітів ЧСС та результат HITL-підтвердження.",
        agent=safety_specialist,
        context=[task_telemetry, task_coaching],
    )

    task_final_synthesis = Task(
        description=(
            f"Початковий запит спортсмена: {user_query}\n\n"
            "Збери результати всіх трьох спеціалістів у єдиний чіткий структурований звіт "
            "українською мовою (1. Телеметрія, 2. План і його plan_id, 3. Статус безпеки та ЧСС)."
        ),
        expected_output="Фінальна зведена відповідь українською мовою без витоку PII.",
        agent=fitness_coordinator,
        context=[task_telemetry, task_coaching, task_safety],
        guardrail=crewai_pii_output_guardrail,
    )

    # 5. Детерміноване виконання екіпажу (гарантує запуск кожного спеціаліста та HITL)
    crew = Crew(
        agents=[telemetry_analyst, training_coach, safety_specialist, fitness_coordinator],
        tasks=[task_telemetry, task_coaching, task_safety, task_final_synthesis],
        process=Process.sequential,
        verbose=True,
    )

    crew_result = crew.kickoff()
    # Додатковий фінальний шар PII redaction для гарантії безпеки
    final_safe_text = redact_pii(str(crew_result)).sanitized_text

    print("\n=== ФІНАЛЬНА ВІДПОВІДЬ (CrewAI MAS) ===\n")
    print(final_safe_text)
    return final_safe_text


if __name__ == "__main__":
    demo_query = (
        "Проаналізуй мої тренування та відновлення за останні 7 днів (користувач athlete_01), "
        "склади безпечний план підготовки до півмарафону на наступний тиждень, збережи його в трекер "
        "та онови поріг попередження пульсу на годиннику до 178 уд/хв для темпових пробіжок. "
        "Мій контакт: o.kovalenko@example.com, +380671234567."
    )
    run_crewai_demo(demo_query)