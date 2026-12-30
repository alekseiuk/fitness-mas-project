"""
Кастомний MCP-сервер для домену «Спорт / Фітнес-трекер» на базі FastMCP.

Надає 4 інструменти:
1. get_workout_history     — історія тренувань користувача.
2. get_recovery_metrics    — біометричні метрики відновлення (HRV, сон, пульс у спокої).
3. log_workout_plan        — збереження тижневого плану тренувань у трекер.
4. update_hr_safety_limits — [РИЗИКОВИЙ / HITL] зміна критичних порогів ЧСС на пристрої.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from mcp.server.fastmcp import FastMCP

# Ініціалізація MCP-сервера
mcp = FastMCP("FitnessTrackerMCP")

# Імітована база даних фітнес-трекера (in-memory сховище для демонстрації та тестів)
FITNESS_DB: dict[str, dict[str, Any]] = {
    "athlete_01": {
        "profile": {
            "name": "Олександр Коваленко",
            "age": 29,
            "email": "o.kovalenko@example.com",
            "phone": "+380671234567",
            "medical_id": "MED-849201",
            "home_gps": "46.4825, 30.7233",
        },
        "workouts": [
            {
                "date": "2026-12-24",
                "type": "easy_run",
                "distance_km": 8.2,
                "duration_min": 46,
                "avg_hr_bpm": 144,
                "max_hr_bpm": 158,
                "calories": 540,
            },
            {
                "date": "2026-12-26",
                "type": "intervals",
                "distance_km": 10.0,
                "duration_min": 49,
                "avg_hr_bpm": 165,
                "max_hr_bpm": 184,
                "calories": 720,
            },
            {
                "date": "2026-12-28",
                "type": "long_run",
                "distance_km": 16.5,
                "duration_min": 95,
                "avg_hr_bpm": 154,
                "max_hr_bpm": 172,
                "calories": 1120,
            },
            {
                "date": "2026-12-29",
                "type": "recovery_mobility",
                "distance_km": 0.0,
                "duration_min": 35,
                "avg_hr_bpm": 102,
                "max_hr_bpm": 118,
                "calories": 180,
            },
        ],
        "recovery": {
            "resting_hr_bpm": 52,
            "hrv_ms": 64,
            "sleep_hours": 7.4,
            "sleep_quality_score": 81,
            "readiness_score": 78,
            "fatigue_level": "moderate",
        },
        "hr_limits": {
            "max_hr_bpm": 191,
            "alert_threshold_bpm": 172,
            "updated_at": "2026-12-01T08:00:00Z",
            "reason": "Базове налаштування за формулою Танаки",
        },
        "saved_plans": [],
    }
}


@mcp.tool()
def get_workout_history(user_id: str, days: int = 7) -> dict[str, Any]:
    """
    Повертає історію тренувань спортсмена за останні N днів та зведену статистику.

    Args:
        user_id: Ідентифікатор користувача (наприклад, 'athlete_01').
        days: Кількість днів для вибірки (від 1 до 90).
    """
    if user_id not in FITNESS_DB:
        return {"status": "error", "message": f"Користувача '{user_id}' не знайдено."}

    if not 1 <= days <= 90:
        return {"status": "error", "message": "Параметр days має бути в межах від 1 до 90."}

    workouts = FITNESS_DB[user_id]["workouts"]
    # Обмежуємо вибірку умовною кількістю записів пропорційно до days
    selected = workouts[-min(len(workouts), max(1, days // 2 + 1)) :] if days < 7 else workouts

    total_distance = round(sum(w["distance_km"] for w in selected), 2)
    total_calories = sum(w["calories"] for w in selected)
    peak_hr = max((w["max_hr_bpm"] for w in selected), default=0)

    return {
        "status": "ok",
        "user_id": user_id,
        "days_requested": days,
        "workouts_count": len(selected),
        "total_distance_km": total_distance,
        "total_calories": total_calories,
        "peak_hr_bpm": peak_hr,
        "workouts": selected,
    }


@mcp.tool()
def get_recovery_metrics(user_id: str) -> dict[str, Any]:
    """
    Повертає актуальні метрики відновлення: HRV, ЧСС у спокої, сон, рівень втоми
    та поточні безпекові пороги ЧСС на пристрої.

    Args:
        user_id: Ідентифікатор користувача.
    """
    if user_id not in FITNESS_DB:
        return {"status": "error", "message": f"Користувача '{user_id}' не знайдено."}

    user_record = FITNESS_DB[user_id]
    return {
        "status": "ok",
        "user_id": user_id,
        "athlete_age": user_record["profile"]["age"],
        "recovery": user_record["recovery"],
        "current_hr_limits": user_record["hr_limits"],
    }


@mcp.tool()
def log_workout_plan(
    user_id: str,
    plan_title: str,
    sessions: list[str],
    intensity: str = "moderate",
) -> dict[str, Any]:
    """
    Зберігає сформований тренувальний план у профіль користувача у фітнес-трекері.

    Args:
        user_id: Ідентифікатор користувача.
        plan_title: Назва плану тренувань.
        sessions: Список запланованих тренувальних сесій.
        intensity: Рівень інтенсивності ('low', 'moderate', 'high').
    """
    if user_id not in FITNESS_DB:
        return {"status": "error", "message": f"Користувача '{user_id}' не знайдено."}

    if intensity not in {"low", "moderate", "high"}:
        return {
            "status": "error",
            "message": "Неприпустимий рівень інтенсивності. Дозволено: low, moderate, high.",
        }

    if not sessions:
        return {"status": "error", "message": "Список сесій не може бути порожнім."}

    plan_entry = {
        "plan_id": f"PLAN-{len(FITNESS_DB[user_id]['saved_plans']) + 1:03d}",
        "title": plan_title,
        "intensity": intensity,
        "sessions": sessions,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    FITNESS_DB[user_id]["saved_plans"].append(plan_entry)

    return {
        "status": "ok",
        "message": f"План '{plan_title}' успішно збережено у фітнес-трекер.",
        "plan": plan_entry,
    }


@mcp.tool()
def update_hr_safety_limits(
    user_id: str,
    max_hr_bpm: int,
    alert_threshold_bpm: int,
    reason: str,
) -> dict[str, Any]:
    """
    [РИЗИКОВИЙ ІНСТРУМЕНТ — ПОТРЕБУЄ HITL]
    Оновлює критичні межі пульсу та поріг аварійного сповіщення на фітнес-годиннику.

    Args:
        user_id: Ідентифікатор користувача.
        max_hr_bpm: Новий максимальний допустимий пульс (100–220 уд/хв).
        alert_threshold_bpm: Поріг тривожного сигналу (90–210 уд/хв, не вище max_hr_bpm).
        reason: Обґрунтування зміни порогів.
    """
    if user_id not in FITNESS_DB:
        return {"status": "error", "message": f"Користувача '{user_id}' не знайдено."}

    if not (100 <= max_hr_bpm <= 220) or not (90 <= alert_threshold_bpm <= 210):
        return {
            "status": "error",
            "message": "Межі пульсу виходять за фізіологічно допустимі діапазони.",
        }

    if alert_threshold_bpm > max_hr_bpm:
        return {
            "status": "error",
            "message": "Поріг попередження не може перевищувати максимальний пульс.",
        }

    previous_limits = FITNESS_DB[user_id]["hr_limits"].copy()
    new_limits = {
        "max_hr_bpm": max_hr_bpm,
        "alert_threshold_bpm": alert_threshold_bpm,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
    }
    FITNESS_DB[user_id]["hr_limits"] = new_limits

    return {
        "status": "ok",
        "message": "Критичні межі ЧСС на пристрої оновлено.",
        "previous_limits": previous_limits,
        "new_limits": new_limits,
    }


if __name__ == "__main__":
    # Запуск MCP-сервера через стандартний ввід/вивід (stdio)
    mcp.run(transport="stdio")