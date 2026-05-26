"""两态权限决策 (PermissionMode + PermissionDecision + evaluate_permission).

两个 PermissionMode:
  - READ_ONLY  只允许 ToolMeta.read_only=True 的工具 (演示沙箱)
  - NORMAL     当前默认: Skill 白名单 + 高危/通知黑名单 (生产)

每次决策返回 PermissionDecision { behavior, reason_type, reason }:
  - allow:  正常调用
  - deny:   拒绝调用
拒绝的几种原因
    工具不在当前技能许可范围内
    只读模式里想用修改类工具
    属于高危风险工具
    没开通权限就想用发通知工具
    校验全部没问题就正常放行

设计原则:
  - 硬墙优先: Skill allowed_tools 不在 → 立刻 deny (不受 mode 影响)
  - fail-closed: 未登记工具按保守默认 (非只读) 处理
  - 决策可解释: 每个 deny 都带 reason_type 枚举
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Literal, Optional, Set

from pydantic import BaseModel

from app.tools.meta import get_meta


class PermissionMode(str, Enum):
    """运行时权限模式."""
    READ_ONLY = "read_only"
    NORMAL = "normal"


ReasonType = Literal[
    "skill_allowlist",  # Skill allowed_tools 不含 (硬墙)
    "guardrail_high",   # 高危黑名单
    "guardrail_notify", # 通知类未授权
    "mode_read_only",   # READ_ONLY 模式拒绝写工具
    "ok",               # allow
]


class PermissionDecision(BaseModel):
    """一次工具调用的权限判定结果."""
    behavior: Literal["allow", "deny"]
    reason_type: ReasonType
    reason: str = ""

    def is_allowed(self) -> bool:
        return self.behavior == "allow"

    def is_blocked(self) -> bool:
        return self.behavior == "deny"


def _get_high_risk_set() -> Set[str]:
    from app.runtime.tool_filter import HIGH_RISK_TOOLS
    return HIGH_RISK_TOOLS


def _get_notification_set() -> Set[str]:
    from app.runtime.tool_filter import NOTIFICATION_TOOLS
    return NOTIFICATION_TOOLS


def evaluate_permission(
    tool_name: str,
    tool_input: Optional[Dict[str, Any]] = None,
    *,
    skill_allowed: Set[str],
    mode: PermissionMode = PermissionMode.NORMAL,
    block_high_risk: bool = True,
    allow_notification: bool = False,
) -> PermissionDecision:
    """三层防御决策.

    决策顺序 (短路返回):
      Layer 0: Skill allowlist (硬墙)
      Layer 1: Mode 限制 (READ_ONLY)
      Layer 2: 静态 Guardrails (高危/通知黑名单)
    """
    meta = get_meta(tool_name)

    # Layer 0: Skill 硬墙 — 只读工具豁免
    if tool_name not in skill_allowed and not meta.effective_read_only(tool_input):
        return PermissionDecision(
            behavior="deny", reason_type="skill_allowlist",
            reason=f"工具 {tool_name!r} 不在当前 Skill 的 allowed_tools 中",
        )

    # Layer 1: Mode 限制
    effective_read_only = meta.effective_read_only(tool_input)
    if mode == PermissionMode.READ_ONLY and not effective_read_only:
        return PermissionDecision(
            behavior="deny", reason_type="mode_read_only",
            reason=f"READ_ONLY 模式只允许只读工具, {tool_name!r} 涉及写操作 / 副作用",
        )

    # Layer 2: 静态 Guardrails
    if block_high_risk and tool_name in _get_high_risk_set():
        return PermissionDecision(
            behavior="deny", reason_type="guardrail_high",
            reason=f"高危工具 {tool_name!r} 被默认拦截",
        )
    if not allow_notification and tool_name in _get_notification_set():
        return PermissionDecision(
            behavior="deny", reason_type="guardrail_notify",
            reason=f"通知类工具 {tool_name!r} 未授权",
        )

    return PermissionDecision(behavior="allow", reason_type="ok")


def parse_permission_mode(value: Optional[str]) -> PermissionMode:
    """容错解析 mode 字符串. 未知值降级为 NORMAL."""
    if not value:
        return PermissionMode.NORMAL
    try:
        return PermissionMode(value.lower().strip())
    except ValueError:
        return PermissionMode.NORMAL
