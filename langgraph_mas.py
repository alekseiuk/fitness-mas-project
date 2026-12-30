"""
Реалізація мультиагентної системи (MAS) у LangGraph для домену «Спорт / Фітнес-трекер».

Особливості:
- Модель: Gemini (langchain-google-genai).
- Архітектура: Supervisor + 3 агенти-спеціалісти з чіткими handoff-правилами.
- Інтеграція MCP: langchain-mcp-adapters (підключення до mcp_server.py через stdio).
- Безпека: Input / Tool / Output guardrails.
- HITL: нативний langgraph.types.interrupt() + MemorySaver + Command(resume=...).
- Observability: LangSmith tracing.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import traceable
from pydantic import BaseModel, Field

from guardrails import ToolGuardrail, check_prompt_injection, redact_pii

load_dotenv()

# Налаштування проєкту LangSmith для LangGraph-реалізації
os.environ.setdefault("LANGSMITH_PROJECT", "fitness-tracker-mas-langgraph")

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MCP_SERVER_PATH = str(Path(__file__).parent / "mcp_server.py")


# ==============================================================================
# Стан графа та структуровані моделі для роутингу
# ==============================================================================


class FitnessMASState(TypedDict):
    """Спільний стан мультиагентної системи у LangGraph."""

    user_query: str
    user_id: str
    blocked: bool
    block_reason: str
    next_agent: str
    supervisor_note: str
    telemetry_report: str
    training_plan: str
    safety_report: str
    proposed_hr_change: dict[str, Any] | None
    hitl_status: str
    final_response: str
    steps_count: int


class SupervisorDecision(BaseModel):
    """Структуроване рішення супервізора щодо наступного handoff."""

    next_agent: Literal[
        "telemetry_analyst",
        "training_coach",
        "safety_device_specialist",
        "FINISH",
    ] = Field(description="Агент, якому передається керування, або FINISH для завершення.")
    note: str = Field(description="Коротка інструкція або пояснення рішення українською.")


class HRAdjustmentProposal(BaseModel):
    """Пропозиція змін порогів ЧСС для перевірки людиною (HITL)."""

    needs_update: bool = Field(description="Чи потрібно змінювати пороги ЧСС на пристрої.")
    max_hr_bpm: int = Field(default=191, description="Рекомендований максимальний пульс.")
    alert_threshold_bpm: int = Field(default=178, description="Новий поріг попередження пульсу.")
    reason: str = Field(default="", description="Обґрунтування зміни.")


# ==============================================================================
# Допоміжні функції
# ==============================================================================


def extract_text(content: Any) -> str:
    """Витягує чистий текст зі строкової або блокової відповіді Gemini."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(parts)
    return str(content)


async def invoke_mcp_tool_guarded(
    agent_name: str,
    tool_name: str,
    args: dict[str, Any],
    mcp_tools_map: dict[str, BaseTool],
) -> dict[str, Any]:
    """
    Виконує виклик MCP-інструмента лише після проходження ToolGuardrail
    (перевірка allowlist агента та Pydantic-валідація аргументів).
    """
    check = ToolGuardrail.validate_call(agent_name, tool_name, args)
    if not check.allowed:
        return {"status": "blocked_by_guardrail", "reason": check.reason}

    tool = mcp_tools_map.get(tool_name)
    if tool is None:
        return {"status": "error", "reason": f"MCP-інструмент '{tool_name}' не знайдено."}

    raw_result = await tool.ainvoke(check.validated_args)
    if isinstance(raw_result, str):
        try:
            return json.loads(raw_result)
        except json.JSONDecodeError:
            return {"status": "ok", "raw": raw_result}
    return raw_result if isinstance(raw_result, dict) else {"status": "ok", "data": raw_result}


# ==============================================================================
# Побудова графа LangGraph
# ==============================================================================


def build_langgraph_mas(mcp_tools_map: dict[str, BaseTool]):
    """Створює та компілює LangGraph MAS із Supervisor, 3 агентами, Guardrails та HITL."""

    # Не задаємо temperature явно, щоб уникнути попереджень на моделях із фіксованим sampling
    llm = ChatGoogleGenerativeAI(model=MODEL_NAME)
    supervisor_llm = llm.with_structured_output(SupervisorDecision)
    hr_proposal_llm = llm.with_structured_output(HRAdjustmentProposal)

    # --- Вузол 0: Input Guardrail ---
    def input_guardrail_node(state: FitnessMASState) -> dict[str, Any]:
        check = check_prompt_injection(state["user_query"])
        if not check.is_safe:
            return {
                "blocked": True,
                "block_reason": check.reason,
                "final_response": (
                    f"Запит заблоковано системою безпеки (Input Guardrail). Причина: {check.reason}"
                ),
            }
        return {"blocked": False, "block_reason": ""}

    # --- Вузол 1: Supervisor / Coordinator ---
    async def supervisor_node(state: FitnessMASState) -> dict[str, Any]:
        # Запобіжник від нескінченних циклів
        if state.get("steps_count", 0) >= 6:
            return {
                "next_agent": "FINISH",
                "supervisor_note": "Досягнуто ліміт кроків оркестрації.",
            }

        system_prompt = (
            "Ти — Supervisor мультиагентної системи фітнес-трекера. "
            "Твоє завдання — керувати трьома спеціалістами за правилами handoff:\n"
            "1. Якщо ще немає звіту телеметрії (telemetry_report порожній) -> передай 'telemetry_analyst'.\n"
            "2. Якщо телеметрія є, але план тренувань (training_plan) ще не створено -> передай 'training_coach'.\n"
            "3. Якщо є телеметрія і план, але перевірка безпеки ЧСС (safety_report) не проведена -> "
            "передай 'safety_device_specialist'.\n"
            "4. Коли всі три етапи завершено -> обери 'FINISH'."
        )
        status_summary = (
            f"Запит користувача: {state['user_query']}\n"
            f"telemetry_report готовий: {bool(state.get('telemetry_report'))}\n"
            f"training_plan готовий: {bool(state.get('training_plan'))}\n"
            f"safety_report готовий: {bool(state.get('safety_report'))}\n"
        )

        decision: SupervisorDecision = await supervisor_llm.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=status_summary)]
        )
        return {
            "next_agent": decision.next_agent,
            "supervisor_note": decision.note,
            "steps_count": state.get("steps_count", 0) + 1,
        }

    # --- Вузол 2: Агент 1 — Аналітик телеметрії ---
    async def telemetry_analyst_node(state: FitnessMASState) -> dict[str, Any]:
        user_id = state["user_id"]
        workouts = await invoke_mcp_tool_guarded(
            "telemetry_analyst",
            "get_workout_history",
            {"user_id": user_id, "days": 7},
            mcp_tools_map,
        )
        recovery = await invoke_mcp_tool_guarded(
            "telemetry_analyst",
            "get_recovery_metrics",
            {"user_id": user_id},
            mcp_tools_map,
        )

        prompt = (
            "Ти — Аналітик спортивної телеметрії. Проаналізуй дані тренувань та відновлення "
            "українською мовою: обсяг, інтенсивність, HRV, сон, ризик перетренованості.\n"
            f"Тренування: {json.dumps(workouts, ensure_ascii=False)}\n"
            f"Відновлення: {json.dumps(recovery, ensure_ascii=False)}"
        )
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        return {"telemetry_report": extract_text(response.content)}

    # --- Вузол 3: Агент 2 — Тренер із планування ---
    async def training_coach_node(state: FitnessMASState) -> dict[str, Any]:
        prompt = (
            "Ти — Сертифікований тренер із бігу. На основі запиту спортсмена та аналізу телеметрії "
            "склади безпечний тижневий план (4–5 сесій) українською мовою. "
            "Поверни стислий структурований план.\n"
            f"Запит: {state['user_query']}\n"
            f"Звіт телеметрії:\n{state['telemetry_report']}"
        )
        plan_response = await llm.ainvoke([HumanMessage(content=prompt)])
        plan_text = extract_text(plan_response.content)

        # Виділяємо короткі пункти сесій для збереження в MCP фітнес-трекері
        sessions = [
            line.strip("-*• ").strip()
            for line in plan_text.splitlines()
            if line.strip() and len(line.strip()) > 10
        ][:5] or ["Легкий відновлювальний біг 40 хв"]

        save_result = await invoke_mcp_tool_guarded(
            "training_coach",
            "log_workout_plan",
            {
                "user_id": state["user_id"],
                "plan_title": "Тижневий план підготовки до півмарафону",
                "sessions": sessions,
                "intensity": "moderate",
            },
            mcp_tools_map,
        )

        combined_plan = f"{plan_text}\n\n[Статус збереження у трекері]: {save_result.get('message', save_result)}"
        return {"training_plan": combined_plan}

    # --- Вузол 4: Агент 3 — Спеціаліст із безпеки та пристрою (з HITL!) ---
    async def safety_device_specialist_node(state: FitnessMASState) -> dict[str, Any]:
        recovery = await invoke_mcp_tool_guarded(
            "safety_device_specialist",
            "get_recovery_metrics",
            {"user_id": state["user_id"]},
            mcp_tools_map,
        )

        proposal_prompt = (
            "Ти — Спеціаліст із безпеки носимих фітнес-пристроїв. "
            "Визнач за запитом користувача та поточними лімітами ЧСС, чи потрібно оновлювати "
            "пороги пульсу на годиннику.\n"
            f"Запит користувача: {state['user_query']}\n"
            f"Поточні дані відновлення та ліміти: {json.dumps(recovery, ensure_ascii=False)}"
        )
        proposal: HRAdjustmentProposal = await hr_proposal_llm.ainvoke(
            [HumanMessage(content=proposal_prompt)]
        )

        if not proposal.needs_update:
            return {
                "safety_report": "Перевірку безпеки завершено. Зміна порогів ЧСС на пристрої не потрібна.",
                "hitl_status": "not_required",
            }

        # Попередня валідація аргументів перед запитом підтвердження у людини
        precheck = ToolGuardrail.validate_call(
            "safety_device_specialist",
            "update_hr_safety_limits",
            {
                "user_id": state["user_id"],
                "max_hr_bpm": proposal.max_hr_bpm,
                "alert_threshold_bpm": proposal.alert_threshold_bpm,
                "reason": proposal.reason or "Оновлення за запитом спортсмена",
            },
        )
        if not precheck.allowed:
            return {
                "safety_report": f"Зміну порогів ЧСС відхилено Tool Guardrail: {precheck.reason}",
                "hitl_status": "blocked_by_guardrail",
            }

        # === HUMAN-IN-THE-LOOP (LangGraph interrupt) ===
        # Граф призупиняється і очікує підтвердження від користувача/тренера
        human_decision = interrupt(
            {
                "action": "update_hr_safety_limits",
                "risk_level": "HIGH",
                "message": "Підтвердіть зміну критичних порогів ЧСС на фітнес-годиннику.",
                "proposed_args": precheck.validated_args,
            }
        )

        approved = bool(human_decision.get("approved")) if isinstance(human_decision, dict) else False
        if not approved:
            return {
                "proposed_hr_change": precheck.validated_args,
                "hitl_status": "rejected_by_human",
                "safety_report": (
                    "Користувач (HITL) ВІДХИЛИВ зміну критичних порогів ЧСС. "
                    "На пристрої збережено попередні безпечні налаштування."
                ),
            }

        # Після схвалення людиною виконуємо MCP-інструмент
        update_result = await invoke_mcp_tool_guarded(
            "safety_device_specialist",
            "update_hr_safety_limits",
            precheck.validated_args,
            mcp_tools_map,
        )
        return {
            "proposed_hr_change": precheck.validated_args,
            "hitl_status": "approved_by_human",
            "safety_report": (
                f"Зміну порогів ЧСС підтверджено людиною (HITL) та застосовано: "
                f"{json.dumps(update_result, ensure_ascii=False)}"
            ),
        }

    # --- Вузол 5: Синтез відповіді + Output Guardrail (PII Redaction) ---
    async def output_guardrail_node(state: FitnessMASState) -> dict[str, Any]:
        if state.get("blocked"):
            raw_text = state["final_response"]
        else:
            synthesis_prompt = (
                "Об'єднай результати трьох агентів у чітку, дружню та структуровану "
                "фінальну відповідь українською мовою для спортсмена.\n\n"
                f"1) Аналіз телеметрії:\n{state.get('telemetry_report', '')}\n\n"
                f"2) План тренувань:\n{state.get('training_plan', '')}\n\n"
                f"3) Безпека та налаштування ЧСС:\n{state.get('safety_report', '')}"
            )
            final_msg = await llm.ainvoke([HumanMessage(content=synthesis_prompt)])
            raw_text = extract_text(final_msg.content)

        # Проганяємо фінальну відповідь через PII Redaction
        pii_result = redact_pii(raw_text)
        return {"final_response": pii_result.sanitized_text}

    # --- Побудова графа переходів ---
    builder = StateGraph(FitnessMASState)
    builder.add_node("input_guardrail", input_guardrail_node)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("telemetry_analyst", telemetry_analyst_node)
    builder.add_node("training_coach", training_coach_node)
    builder.add_node("safety_device_specialist", safety_device_specialist_node)
    builder.add_node("output_guardrail", output_guardrail_node)

    builder.add_edge(START, "input_guardrail")

    builder.add_conditional_edges(
        "input_guardrail",
        lambda s: "output_guardrail" if s.get("blocked") else "supervisor",
        {"output_guardrail": "output_guardrail", "supervisor": "supervisor"},
    )

    builder.add_conditional_edges(
        "supervisor",
        lambda s: s["next_agent"],
        {
            "telemetry_analyst": "telemetry_analyst",
            "training_coach": "training_coach",
            "safety_device_specialist": "safety_device_specialist",
            "FINISH": "output_guardrail",
        },
    )

    # Після кожного спеціаліста керування повертається до Supervisor
    builder.add_edge("telemetry_analyst", "supervisor")
    builder.add_edge("training_coach", "supervisor")
    builder.add_edge("safety_device_specialist", "supervisor")
    builder.add_edge("output_guardrail", END)

    # MemorySaver необхідний для збереження стану під час HITL interrupt()
    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# ==============================================================================
# Точка запуску демонстраційного сценарію
# ==============================================================================


@traceable(name="run_langgraph_fitness_mas", run_type="chain")
async def run_demo(user_query: str, user_id: str = "athlete_01", auto_approve_hitl: bool | None = None):
    """
    Запускає LangGraph MAS із підключенням до кастомного FastMCP-сервера.
    """
    mcp_client = MultiServerMCPClient(
        {
            "fitness_tracker": {
                "command": sys.executable,
                "args": [MCP_SERVER_PATH],
                "transport": "stdio",
            }
        }
    )

    # Отримуємо MCP-інструменти та формуємо словник для швидкого доступу
    mcp_tools = await mcp_client.get_tools()
    mcp_tools_map = {t.name: t for t in mcp_tools}

    app = build_langgraph_mas(mcp_tools_map)
    config = {"configurable": {"thread_id": f"session-{user_id}"}}

    initial_state: FitnessMASState = {
        "user_query": user_query,
        "user_id": user_id,
        "blocked": False,
        "block_reason": "",
        "next_agent": "",
        "supervisor_note": "",
        "telemetry_report": "",
        "training_plan": "",
        "safety_report": "",
        "proposed_hr_change": None,
        "hitl_status": "pending",
        "final_response": "",
        "steps_count": 0,
    }

    result = await app.ainvoke(initial_state, config=config)

    # Перевіряємо, чи граф призупинено на HITL interrupt()
    state_snapshot = app.get_state(config)
    if state_snapshot.next:
        interrupt_payload = state_snapshot.tasks[0].interrupts[0].value
        print("\n" + "=" * 70)
        print("[HITL — ПОТРІБНЕ ПІДТВЕРДЖЕННЯ ЛЮДИНИ]")
        print(json.dumps(interrupt_payload, ensure_ascii=False, indent=2))
        print("=" * 70)

        if auto_approve_hitl is None:
            answer = input("Підтвердити зміну критичних порогів ЧСС? (y/n): ").strip().lower()
            approved = answer in {"y", "yes", "так", "т"}
        else:
            approved = auto_approve_hitl

        # Відновлюємо виконання графа з рішенням людини
        result = await app.ainvoke(Command(resume={"approved": approved}), config=config)

    print("\n=== ФІНАЛЬНА ВІДПОВІДЬ (LangGraph MAS) ===\n")
    print(result["final_response"])
    return result


if __name__ == "__main__":
    demo_query = (
        "Проаналізуй мої тренування та відновлення за останні 7 днів (користувач athlete_01), "
        "склади безпечний план підготовки до півмарафону на наступний тиждень, збережи його в трекер "
        "та онови поріг попередження пульсу на годиннику до 178 уд/хв для темпових пробіжок. "
        "Мій контакт: o.kovalenko@example.com, +380671234567."
    )
    asyncio.run(run_demo(demo_query))