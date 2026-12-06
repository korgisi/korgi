"""Shared SQLAlchemy subquery builders for per-chat live status counters."""

from __future__ import annotations

from sqlalchemy import Subquery, case, func, select

from src.db.models import ChatRun, Goal, Notification
from src.domain.chat_run.models import RUN_WAITING_INPUT
from src.domain.goal.models import GOAL_ACTIVE_STATUSES, GOAL_NON_TERMINAL_STATUSES


def build_chat_state_subqueries(
    user_id: str,
) -> tuple[Subquery, Subquery, Subquery]:
    """Return `(unread, waiting, active_goal)` subqueries keyed by `chat_id`."""
    unread = (
        select(Notification.chat_id, func.count().label("count"))
        .where(Notification.user_id == user_id, Notification.read_at.is_(None))
        .group_by(Notification.chat_id)
        .subquery()
    )
    waiting = (
        select(ChatRun.chat_id, ChatRun.id.label("run_id"))
        .where(
            ChatRun.user_id == user_id,
            ChatRun.parent_run_id.is_(None),
            ChatRun.status == RUN_WAITING_INPUT,
        )
        .subquery()
    )
    goal_priority = case((Goal.status.in_(GOAL_ACTIVE_STATUSES), 0), else_=1)
    ranked_goals = (
        select(
            Goal.chat_id,
            Goal.status.label("goal_status"),
            func.row_number()
            .over(
                partition_by=Goal.chat_id,
                order_by=(goal_priority, Goal.updated_at.desc(), Goal.id.desc()),
            )
            .label("rn"),
        )
        .where(
            Goal.user_id == user_id,
            Goal.status.in_(GOAL_NON_TERMINAL_STATUSES),
        )
        .subquery()
    )
    active_goal = (
        select(ranked_goals.c.chat_id, ranked_goals.c.goal_status)
        .where(ranked_goals.c.rn == 1)
        .subquery()
    )
    return unread, waiting, active_goal
