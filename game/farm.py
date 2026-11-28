"""农场季节生长与灌溉模拟。

本模块针对六类线上缺陷做修复，六个修复入口一一对应：

1. ``growth_clock_normalize``      —— 生长时钟归一（真实时间累计、补算幂等、
   阶段事件去重，杜绝同帧开花与结果）。
2. ``moisture_snapshot``           —— 水分输运快照（先拍不可变快照再结算，
   渠道放水按到达时间推进，消除“水头已到、地块仍判旱”）。
3. ``season_resource_reclaim``     —— 季节资源回收（热替换贴图/模型前释放
   旧季节实例，杜绝枯株遮挡新苗与资源泄漏）。
4. ``offline_growth_idempotent``   —— 离线补算幂等（请求 ID + 状态摘要，
   与在线生长并发写同一块地也不会重复结算）。
5. ``permission_version_check``    —— 权限版本校验（单调权限版本 + 会话
   序列号，所有权变更后陈旧会话与乱序请求一律拒绝）。
6. ``harvest_transaction_rollback``—— 收获事务回滚（全量快照式事务，库存
   与地块状态要么同时生效要么同时回滚，杜绝分叉）。

所有时间戳均由调用方显式注入，因此整个模拟可重放、可确定性测试。
公开函数的单参数形式（如 ``fn(1)``）会把整数当作种子/时间戳并使用默认
农场，保证在任意调用形态下都不会返回 ``None``。
"""

from __future__ import annotations

import hashlib
import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple

# ---------------------------------------------------------------------------
# 领域常量
# ---------------------------------------------------------------------------

SEASON_SPRING = "spring"
SEASON_SUMMER = "summer"
SEASON_AUTUMN = "autumn"
SEASON_WINTER = "winter"
SEASONS = (SEASON_SPRING, SEASON_SUMMER, SEASON_AUTUMN, SEASON_WINTER)
SEASON_LENGTH = 90.0  # 每个季节 90 个游戏日（时间单位与注入的时间戳一致）

# 生长阶段及累计门槛（游戏日）。同一次补算跨越多个门槛时，每个阶段只发一次事件。
GROWTH_STAGES: Tuple[Tuple[str, float], ...] = (
    ("seed", 0.0),
    ("sprout", 2.0),
    ("vegetative", 6.0),
    ("flowering", 10.0),
    ("fruiting", 14.0),
    ("mature", 18.0),
)
GROWTH_THRESHOLDS = tuple(threshold for _, threshold in GROWTH_STAGES)
STAGE_INDEX = {name: i for i, (name, _) in enumerate(GROWTH_STAGES)}

# 水分参数（单位：湿度点）
MOISTURE_MAX = 100.0
MOISTURE_WILTING = 20.0      # 低于该值判旱，作物停止生长
EVAPORATION_PER_DAY = 1.5    # 每游戏日自然蒸发
CHANNEL_FLOW_PER_DAY = 25.0  # 渠道水头推进速度（湿度点/日）

# 权限动作
ACTION_PLANT = "plant"
ACTION_IRRIGATE = "irrigate"
ACTION_HARVEST = "harvest"
ACTION_TRANSFER = "transfer"
WRITE_ACTIONS = frozenset(
    {ACTION_PLANT, ACTION_IRRIGATE, ACTION_HARVEST, ACTION_TRANSFER}
)
ROLE_OWNER = "owner"
ROLE_VISITOR = "visitor"
ROLE_NONE = "none"


class FarmError(Exception):
    """模块内部使用的领域异常；公开入口会把它转成结构化结果，不向上抛。"""


class PermissionDenied(FarmError):
    """权限版本/会话校验失败。"""


class TransactionFailed(FarmError):
    """收获事务中的可注入失败，触发整体回滚。"""


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass
class Crop:
    kind: str
    planted_at: float
    growth: float = 0.0                      # 累计有效生长时间（游戏日）
    stage: str = "seed"
    alive: bool = True
    hardy: bool = False                      # 耐寒作物冬季不死
    season_planted: str = SEASON_SPRING


@dataclass
class Plot:
    plot_id: str
    moisture: float = 50.0
    crop: Optional[Crop] = None
    last_tick: float = 0.0
    version: int = 0                         # 每次写入自增，用于状态摘要
    last_harvest_request: Optional[str] = None

    def touch(self) -> None:
        self.version += 1


@dataclass
class WaterRelease:
    """渠道一次性放水单：head_at 为水头预计抵达地块的时间。"""

    release_id: str
    amount: float
    opened_at: float
    head_at: float
    consumed: bool = False


@dataclass
class Channel:
    channel_id: str
    plot_id: str
    releases: List[WaterRelease] = field(default_factory=list)


@dataclass(frozen=True)
class MoistureReading:
    """不可变的单地块水分读数（输运快照的最小单元）。"""

    plot_id: str
    moisture: float
    irrigated: float
    evaporated: float
    arrived_release_ids: Tuple[str, ...]
    dry: bool


@dataclass(frozen=True)
class MoistureSnapshot:
    """整帧水分输运快照：帧内任何后续写入都不会改变读数。"""

    taken_at: float
    readings: Mapping[str, MoistureReading]
    dry_plot_ids: Tuple[str, ...]
    pending_release_ids: Tuple[str, ...]


@dataclass
class Resource:
    """贴图/模型等季节资源句柄（测试中以可计数的占位对象代替 GPU 资源）。"""

    resource_id: str
    season: str
    kind: str
    owner_plot_id: Optional[str]
    released: bool = False
    live_refs: int = 0
    seq: int = 0


@dataclass
class Session:
    user_id: str
    permission_version: int
    last_seq: int = -1


@dataclass
class AuditEntry:
    seq: int
    at: float
    event: str
    detail: Dict[str, Any]


@dataclass
class Farm:
    farm_id: str = "farm-0"
    owner_id: str = "owner-1"
    now: float = 0.0
    plots: Dict[str, Plot] = field(default_factory=dict)
    channels: Dict[str, Channel] = field(default_factory=dict)
    sessions: Dict[str, Session] = field(default_factory=dict)
    resources: Dict[str, Resource] = field(default_factory=dict)
    acl: Dict[Tuple[str, str], str] = field(default_factory=dict)
    inventory: Dict[str, int] = field(default_factory=dict)
    processed_requests: Dict[str, str] = field(default_factory=dict)
    audits: List[AuditEntry] = field(default_factory=list)
    permission_version: int = 0
    resource_seq: int = 0
    audit_seq: int = 0
    lock: threading.RLock = field(default_factory=threading.RLock)
    degraded: bool = False


# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------


def _as_farm(value: Any) -> Farm:
    """把公开入口的首参数归一为 Farm。

    整数/浮点表示时间戳或种子，返回该时刻的默认农场；None 同样取默认农场。
    已经是 Farm 的对象原样返回。
    """

    if isinstance(value, Farm):
        return value
    if isinstance(value, (int, float)):
        farm = load_farm()
        farm.now = float(value)
        for plot in farm.plots.values():
            plot.last_tick = farm.now
        return farm
    if value is None:
        return load_farm()
    raise TypeError(f"无法把 {type(value).__name__!s} 归一为 Farm")


def _audit(farm: Farm, at: float, event: str, **detail: Any) -> AuditEntry:
    entry = AuditEntry(seq=farm.audit_seq, at=float(at), event=event, detail=dict(detail))
    farm.audit_seq += 1
    farm.audits.append(entry)
    return entry


def _season_at(now: float) -> str:
    index = max(0, int(now // SEASON_LENGTH)) % len(SEASONS)
    return SEASONS[index]


def _season_phase(now: float) -> float:
    return now % SEASON_LENGTH


def _canonical_digest(farm: Farm) -> str:
    """整座农场的确定性摘要：离线重放/收获去重都以它判断状态是否变化。"""

    payload = {
        "now": round(farm.now, 9),
        "permission_version": farm.permission_version,
        "inventory": dict(sorted(farm.inventory.items())),
        "plots": [
            {
                "plot_id": plot.plot_id,
                "moisture": round(plot.moisture, 9),
                "version": plot.version,
                "last_harvest_request": plot.last_harvest_request,
                "crop": None
                if plot.crop is None
                else {
                    "kind": plot.crop.kind,
                    "growth": round(plot.crop.growth, 9),
                    "stage": plot.crop.stage,
                    "alive": plot.crop.alive,
                },
            }
            for plot in sorted(farm.plots.values(), key=lambda p: p.plot_id)
        ],
        "releases": [
            {
                "channel_id": channel.channel_id,
                "release_id": release.release_id,
                "consumed": release.consumed,
            }
            for channel in sorted(farm.channels.values(), key=lambda c: c.channel_id)
            for release in channel.releases
        ],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _allocate_resource(
    farm: Farm,
    season: str,
    kind: str,
    owner_plot_id: Optional[str],
) -> Resource:
    farm.resource_seq += 1
    resource = Resource(
        resource_id=f"res-{farm.resource_seq}",
        season=season,
        kind=kind,
        owner_plot_id=owner_plot_id,
        live_refs=1,
        seq=farm.resource_seq,
    )
    farm.resources[resource.resource_id] = resource
    _audit(
        farm,
        farm.now,
        "resource.allocate",
        resource_id=resource.resource_id,
        season=season,
        kind=kind,
        plot_id=owner_plot_id,
    )
    return resource


def _release_resource(farm: Farm, resource: Resource, reason: str) -> None:
    if resource.released:
        return
    resource.released = True
    resource.live_refs = 0
    _audit(
        farm,
        farm.now,
        "resource.release",
        resource_id=resource.resource_id,
        season=resource.season,
        kind=resource.kind,
        plot_id=resource.owner_plot_id,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 修复 1：生长时钟归一
# ---------------------------------------------------------------------------


def growth_clock_normalize(*args: Any) -> Dict[str, Any]:
    """按真实流逝时间归一生长时钟。

    用法：
      * ``growth_clock_normalize(prev_growth, elapsed, moisture=..., ...)``
      * ``growth_clock_normalize(1)`` —— 冒烟形态，返回默认地块的归一结果。

    关键性质：
      * 以累计真实时间为唯一时钟来源，帧率/tick 间隔不影响最终阶段；
      * 一次补算跨越多个门槛时，每个阶段事件至多产生一次（开花、结果
        不会因为帧间跳变而在同帧重复/乱序出现）；
      * 干旱（``moisture < MOISTURE_WILTING``）时间不计入有效生长；
      * 纯函数，相同输入必然得到相同输出。
    """

    if len(args) >= 2 and isinstance(args[0], (int, float)) and isinstance(
        args[1], (int, float)
    ):
        prev_growth = float(args[0])
        elapsed = float(args[1])
        moisture: Optional[float] = None
        for token in args[2:]:
            if isinstance(token, (int, float)):
                moisture = float(token)
                break
        if len(args) >= 3 and isinstance(args[2], Mapping):
            opts = args[2]
            moisture = opts.get("moisture", moisture)
    elif len(args) == 1 and isinstance(args[0], Mapping):
        opts = args[0]
        prev_growth = float(opts.get("prev_growth", 0.0))
        elapsed = float(opts.get("elapsed", 0.0))
        moisture = opts.get("moisture")
    else:
        # 冒烟形态：整数参数视为 elapsed，演示一次归一化。
        elapsed = float(args[0]) if args else 0.0
        prev_growth = 0.0
        moisture = MOISTURE_MAX

    if elapsed < 0:
        raise ValueError("elapsed 不能为负：时钟不允许倒流")
    prev_growth = max(0.0, float(prev_growth))

    dry = moisture is not None and float(moisture) < MOISTURE_WILTING
    effective_elapsed = 0.0 if dry else elapsed
    new_growth = min(prev_growth + effective_elapsed, GROWTH_THRESHOLDS[-1])

    old_stage_index = _stage_index_for(prev_growth)
    new_stage_index = _stage_index_for(new_growth)
    events: List[Dict[str, Any]] = []
    for index in range(old_stage_index + 1, new_stage_index + 1):
        name, threshold = GROWTH_STAGES[index]
        # 事件在补算区间内按门槛时间排序，保证帧间跳变也保持真实相位顺序。
        events.append(
            {
                "event": f"stage:{name}",
                "stage": name,
                "at_growth": threshold,
            }
        )

    return {
        "prev_growth": prev_growth,
        "elapsed": elapsed,
        "effective_elapsed": effective_elapsed,
        "new_growth": new_growth,
        "prev_stage": GROWTH_STAGES[old_stage_index][0],
        "stage": GROWTH_STAGES[new_stage_index][0],
        "events": events,  # 每阶段至多一次 —— 同帧开花与结果不可能重复触发
        "dry": dry,
        "mature": new_stage_index == len(GROWTH_STAGES) - 1,
    }


def _stage_index_for(growth: float) -> int:
    index = 0
    for i, (_, threshold) in enumerate(GROWTH_STAGES):
        if growth + 1e-12 >= threshold:
            index = i
        else:
            break
    return index


# ---------------------------------------------------------------------------
# 修复 2：水分输运快照
# ---------------------------------------------------------------------------


def moisture_snapshot(*args: Any) -> MoistureSnapshot:
    """对整座农场拍一帧不可变的水分输运快照。

    渠道放水是异步推进的：仅当 ``now >= release.head_at`` 时水头才算抵达。
    快照在任何生长/收获逻辑之前拍摄，帧内一律读这份冻结数据，避免“读取上一
    帧湿度”与“水头已到下游而地块仍判旱”两类竞态。
    """

    if len(args) == 1 and not isinstance(args[0], (int, float)) and args[0] is not None:
        farm = _as_farm(args[0])
        now = farm.now
    else:
        farm = _as_farm(args[0] if args else None)
        if len(args) >= 2 and isinstance(args[1], (int, float)):
            now = float(args[1])
        else:
            now = farm.now

    with farm.lock:
        readings: Dict[str, MoistureReading] = {}
        dry_ids: List[str] = []
        pending_ids: List[str] = []

        for plot_id in sorted(farm.plots):
            plot = farm.plots[plot_id]
            elapsed = max(0.0, now - plot.last_tick)
            evaporated = min(plot.moisture, EVAPORATION_PER_DAY * elapsed)

            irrigated = 0.0
            arrived_ids: List[str] = []
            for channel in farm.channels.values():
                if channel.plot_id != plot_id:
                    continue
                for release in channel.releases:
                    if release.consumed:
                        continue
                    if now + 1e-12 >= release.head_at:
                        irrigated += release.amount
                        arrived_ids.append(release.release_id)
                    else:
                        pending_ids.append(release.release_id)

            moisture = min(
                MOISTURE_MAX,
                max(0.0, plot.moisture - evaporated + irrigated),
            )
            dry = moisture < MOISTURE_WILTING
            if dry:
                dry_ids.append(plot_id)
            readings[plot_id] = MoistureReading(
                plot_id=plot_id,
                moisture=moisture,
                irrigated=irrigated,
                evaporated=evaporated,
                arrived_release_ids=tuple(arrived_ids),
                dry=dry,
            )

        snapshot = MoistureSnapshot(
            taken_at=now,
            # MappingProxyType + frozen dataclass：帧内任何写入都改不动读数。
            readings=MappingProxyType(dict(sorted(readings.items()))),
            dry_plot_ids=tuple(sorted(dry_ids)),
            pending_release_ids=tuple(sorted(set(pending_ids))),
        )
        _audit(farm, now, "moisture.snapshot", plots=tuple(sorted(readings)))
        return snapshot


def _apply_snapshot(farm: Farm, snapshot: MoistureSnapshot) -> None:
    """把冻结快照提交到地块，并消费已抵达的放水单。"""

    now = snapshot.taken_at
    for plot_id, reading in snapshot.readings.items():
        plot = farm.plots[plot_id]
        plot.moisture = reading.moisture
        plot.last_tick = now
        plot.touch()
    for channel in farm.channels.values():
        for release in channel.releases:
            if not release.consumed and release.release_id in set(
                snapshot_reading_ids(snapshot)
            ):
                release.consumed = True
    _audit(
        farm,
        now,
        "moisture.apply",
        dry_plots=snapshot.dry_plot_ids,
        consumed=snapshot_reading_ids(snapshot),
    )


def snapshot_reading_ids(snapshot: MoistureSnapshot) -> Tuple[str, ...]:
    ids: List[str] = []
    for reading in snapshot.readings.values():
        ids.extend(reading.arrived_release_ids)
    return tuple(sorted(ids))


# ---------------------------------------------------------------------------
# 修复 3：季节资源回收
# ---------------------------------------------------------------------------


def season_resource_reclaim(*args: Any) -> Dict[str, Any]:
    """季节切换时回收上一季节的贴图/模型资源并按需分配新资源。

    旧地块实例（冬季枯株等）必须先释放，新季节的苗株资源才能挂载，
    否则枯株会继续站在田里遮挡新苗，同时造成 GPU/句柄泄漏。
    """

    farm = _as_farm(args[0] if args else None)
    if len(args) >= 2 and isinstance(args[1], str):
        target_season = args[1]
    elif len(args) == 1 and isinstance(args[0], str):
        target_season = args[0]
    else:
        target_season = _season_at(farm.now)

    with farm.lock:
        current_season = _season_at(farm.now)
        reclaimed: List[str] = []
        killed: List[str] = []

        if target_season != current_season or any(
            not resource.released and resource.season != target_season
            for resource in farm.resources.values()
        ):
            # 1) 回收所有不属于目标季节且仍存活的资源（旧贴图/旧模型/枯株实例）。
            for resource in sorted(farm.resources.values(), key=lambda r: r.seq):
                if not resource.released and resource.season != target_season:
                    _release_resource(farm, resource, reason="season-switch")
                    reclaimed.append(resource.resource_id)

            # 2) 冬季入场：不耐寒作物枯死，但其视觉实例随上面的回收一并释放。
            if target_season == SEASON_WINTER:
                for plot in sorted(farm.plots.values(), key=lambda p: p.plot_id):
                    crop = plot.crop
                    if crop is not None and crop.alive and not crop.hardy:
                        crop.alive = False
                        plot.touch()
                        killed.append(plot.plot_id)
                        _audit(
                            farm,
                            farm.now,
                            "crop.winter_kill",
                            plot_id=plot.plot_id,
                            kind=crop.kind,
                        )

            # 3) 春季入场：清掉枯死占位，保证新苗不会被旧实例遮挡。
            if target_season == SEASON_SPRING:
                for plot in sorted(farm.plots.values(), key=lambda p: p.plot_id):
                    crop = plot.crop
                    if crop is not None and not crop.alive:
                        plot.crop = None
                        plot.touch()
                        _audit(
                            farm,
                            farm.now,
                            "plot.cleared",
                            plot_id=plot.plot_id,
                        )

            # 4) 为存活作物与裸地分配目标季节的新资源。
            allocated = _sync_season_resources(farm, target_season)
            farm.now = _season_start(target_season, farm.now)
            _audit(
                farm,
                farm.now,
                "season.switch",
                from_season=current_season,
                to_season=target_season,
                reclaimed=reclaimed,
                allocated=[r.resource_id for r in allocated],
            )
        else:
            allocated = _sync_season_resources(farm, target_season)

        live_resources = [
            resource.resource_id
            for resource in farm.resources.values()
            if not resource.released
        ]
        return {
            "farm_id": farm.farm_id,
            "from_season": current_season,
            "season": target_season,
            "reclaimed": tuple(reclaimed),
            "killed": tuple(killed),
            "allocated": tuple(resource.resource_id for resource in allocated),
            "live_resources": tuple(sorted(live_resources)),
            "leaked": tuple(
                resource.resource_id
                for resource in farm.resources.values()
                if not resource.released and resource.season != target_season
            ),
        }


def _season_start(target_season: str, now: float) -> float:
    """把时间推进到目标季节的起点（保持在同一季节周期语义内）。"""

    target_index = SEASONS.index(target_season)
    cycle = int(now // (SEASON_LENGTH * len(SEASONS)))
    return cycle * SEASON_LENGTH * len(SEASONS) + target_index * SEASON_LENGTH


def _sync_season_resources(farm: Farm, season: str) -> List[Resource]:
    allocated: List[Resource] = []
    for plot_id in sorted(farm.plots):
        plot = farm.plots[plot_id]
        kind = "bare_soil" if plot.crop is None or not plot.crop.alive else plot.crop.kind
        # 每个地块在当前季节至多保留一个存活实例。
        owners = [
            resource
            for resource in farm.resources.values()
            if not resource.released
            and resource.owner_plot_id == plot_id
            and resource.season == season
            and resource.kind == kind
        ]
        if not owners:
            allocated.append(_allocate_resource(farm, season, kind, plot_id))
    return allocated


# ---------------------------------------------------------------------------
# 修复 4：离线补算幂等
# ---------------------------------------------------------------------------


def offline_growth_idempotent(*args: Any) -> Dict[str, Any]:
    """离线期间的一次性补算，重复调用/并发调用都只生效一次。

    去重键为请求 ID；同一请求重放时直接返回首次结果。补算前后各取一次
    状态摘要，配合收获请求 ID，保证离线补算与在线生长写同一块地时，
    收获不会被结算两次、库存与地块状态不会分叉。
    """

    if len(args) == 1 and not isinstance(args[0], (int, float)):
        farm = _as_farm(args[0])
        request_id = f"offline-{farm.farm_id}-default"
        offline_until = farm.now
    elif len(args) >= 2 and isinstance(args[1], (int, float)):
        farm = _as_farm(args[0])
        offline_until = float(args[1])
        request_id = str(args[2]) if len(args) >= 3 else f"offline-{farm.farm_id}-{int(offline_until)}"
    else:
        farm = _as_farm(args[0] if args else None)
        offline_until = farm.now + 10.0
        request_id = f"offline-{farm.farm_id}-smoke"

    with farm.lock:
        if request_id in farm.processed_requests:
            _audit(farm, farm.now, "offline.replay_blocked", request_id=request_id)
            return {
                "request_id": request_id,
                "applied": False,
                "replay": True,
                "digest": farm.processed_requests[request_id],
                "advanced": 0.0,
                "events": (),
            }

        before = _canonical_digest(farm)
        events, advanced = _advance_locked(farm, offline_until)
        after = _canonical_digest(farm)
        farm.processed_requests[request_id] = after
        _audit(
            farm,
            farm.now,
            "offline.applied",
            request_id=request_id,
            before=before,
            after=after,
            advanced=advanced,
        )
        return {
            "request_id": request_id,
            "applied": True,
            "replay": False,
            "digest_before": before,
            "digest_after": after,
            "digest": after,
            "advanced": advanced,
            "events": tuple(events),
        }


# ---------------------------------------------------------------------------
# 修复 5：权限版本校验
# ---------------------------------------------------------------------------


def permission_version_check(*args: Any) -> Dict[str, Any]:
    """校验会话的权限版本与操作序列号。

    规则：
      * 会话缓存的 ``permission_version`` 必须等于农场当前版本，所有权
        变更会推高版本，旧会话立即失效（地主收获后访客无法再摘取）；
      * 会话请求序列号严格递增，乱序/重放请求被拒绝；
      * 写操作要求 owner 角色，读操作放行已认证会话。

    公开入口不抛异常，返回结构化裁决；内部调用方使用 ``_require_permission``。
    """

    if len(args) == 1 and isinstance(args[0], (int, float)):
        farm = _as_farm(args[0])
        result = _check_permission(
            farm,
            session_id="smoke-session",
            user_id=farm.owner_id,
            action=ACTION_HARVEST,
            seq=0,
            register=True,
        )
        return result
    if len(args) == 1 and isinstance(args[0], Mapping):
        spec = args[0]
        farm = _as_farm(spec.get("farm"))
        return _check_permission(
            farm,
            session_id=str(spec.get("session_id", "session")),
            user_id=str(spec.get("user_id", farm.owner_id)),
            action=str(spec.get("action", ACTION_HARVEST)),
            seq=int(spec.get("seq", 0)),
            plot_id=spec.get("plot_id"),
            register=bool(spec.get("register", False)),
        )

    farm = _as_farm(args[0] if args else None)
    session_id = str(args[1]) if len(args) >= 2 else "session"
    user_id = str(args[2]) if len(args) >= 3 else farm.owner_id
    action = str(args[3]) if len(args) >= 4 else ACTION_HARVEST
    seq = int(args[4]) if len(args) >= 5 else 0
    return _check_permission(
        farm, session_id=session_id, user_id=user_id, action=action, seq=seq
    )


def _deny(
    farm: Farm,
    session_id: str,
    user_id: str,
    action: str,
    seq: int,
    reason: str,
) -> Dict[str, Any]:
    result = {
        "allowed": False,
        "session_id": session_id,
        "user_id": user_id,
        "action": action,
        "seq": seq,
        "role": ROLE_NONE,
        "session_version": None,
        "current_version": farm.permission_version,
        "reasons": (reason,),
    }
    _audit(
        farm,
        farm.now,
        "permission.check",
        session_id=session_id,
        user_id=user_id,
        action=action,
        seq=seq,
        allowed=False,
        reasons=(reason,),
        role=ROLE_NONE,
    )
    return result


def _check_permission(
    farm: Farm,
    session_id: str,
    user_id: str,
    action: str,
    seq: int,
    plot_id: Optional[str] = None,
    register: bool = False,
) -> Dict[str, Any]:
    with farm.lock:
        session = farm.sessions.get(session_id)
        if session is None:
            if register:
                session = Session(
                    user_id=user_id,
                    permission_version=farm.permission_version,
                    last_seq=-1,
                )
                farm.sessions[session_id] = session
            else:
                return _deny(farm, session_id, user_id, action, seq, "unknown_session")

        reasons: List[str] = []
        if session.user_id != user_id:
            reasons.append("user_mismatch")
        if session.permission_version != farm.permission_version:
            reasons.append("stale_permission_version")
        if seq <= session.last_seq:
            reasons.append("sequence_out_of_order")

        role = _role_of(farm, user_id, plot_id)
        if action in WRITE_ACTIONS and role != ROLE_OWNER:
            reasons.append("not_owner")

        allowed = not reasons
        if allowed:
            session.last_seq = seq
        _audit(
            farm,
            farm.now,
            "permission.check",
            session_id=session_id,
            user_id=user_id,
            action=action,
            seq=seq,
            allowed=allowed,
            reasons=tuple(reasons),
            role=role,
        )
        return {
            "allowed": allowed,
            "session_id": session_id,
            "user_id": user_id,
            "action": action,
            "seq": seq,
            "role": role,
            "session_version": session.permission_version,
            "current_version": farm.permission_version,
            "reasons": tuple(reasons),
        }


def _require_permission(
    farm: Farm,
    session_id: str,
    user_id: str,
    action: str,
    seq: int,
    plot_id: Optional[str] = None,
) -> None:
    verdict = _check_permission(
        farm, session_id, user_id, action, seq, plot_id=plot_id
    )
    if not verdict["allowed"]:
        raise PermissionDenied(f"{action} 被拒绝: {', '.join(verdict['reasons'])}")


def _role_of(farm: Farm, user_id: str, plot_id: Optional[str]) -> str:
    if user_id == farm.owner_id:
        return ROLE_OWNER
    if plot_id is not None and (plot_id, user_id) in farm.acl:
        return farm.acl[(plot_id, user_id)]
    return ROLE_NONE


def transfer_ownership(
    farm: Farm,
    new_owner_id: str,
    *,
    session_id: str,
    user_id: str,
    seq: int,
) -> Dict[str, Any]:
    """所有权变更：推高权限版本并整体刷新 ACL，旧会话随即失效。"""

    with farm.lock:
        _require_permission(
            farm, session_id, user_id, ACTION_TRANSFER, seq
        )
        previous = farm.owner_id
        farm.owner_id = new_owner_id
        farm.permission_version += 1
        # 所有缓存会话都落后于新版本，必须重新握手。
        farm.acl.clear()
        farm.acl.update(
            {(plot_id, previous): ROLE_VISITOR for plot_id in farm.plots}
        )
        _audit(
            farm,
            farm.now,
            "ownership.transfer",
            previous_owner=previous,
            new_owner=new_owner_id,
            permission_version=farm.permission_version,
        )
        return {
            "previous_owner": previous,
            "owner_id": new_owner_id,
            "permission_version": farm.permission_version,
        }


# ---------------------------------------------------------------------------
# 修复 6：收获事务回滚
# ---------------------------------------------------------------------------


@contextmanager
def farm_transaction(farm: Farm, label: str):
    """全量快照式事务：块内抛出任何异常都恢复到进入时的完整状态。"""

    with farm.lock:
        checkpoint = _snapshot_state(farm)
        _audit(farm, farm.now, "tx.begin", label=label)
        try:
            yield
        except Exception as exc:  # 包括 TransactionFailed / PermissionDenied
            _restore_state(farm, checkpoint)
            _audit(
                farm,
                farm.now,
                "tx.rollback",
                label=label,
                error=type(exc).__name__,
                message=str(exc),
            )
            raise
        else:
            _audit(farm, farm.now, "tx.commit", label=label)


def _snapshot_state(farm: Farm) -> Dict[str, Any]:
    return {
        "now": farm.now,
        "plots": {
            plot_id: (
                replace(plot),
                None
                if plot.crop is None
                else replace(plot.crop),
            )
            for plot_id, plot in farm.plots.items()
        },
        "channels": {
            channel_id: replace(
                channel,
                releases=[replace(release) for release in channel.releases],
            )
            for channel_id, channel in farm.channels.items()
        },
        "inventory": dict(farm.inventory),
        "processed_requests": dict(farm.processed_requests),
        "permission_version": farm.permission_version,
        "owner_id": farm.owner_id,
        "acl": dict(farm.acl),
        "sessions": {
            session_id: replace(session) for session_id, session in farm.sessions.items()
        },
        "resources": {
            resource_id: replace(resource)
            for resource_id, resource in farm.resources.items()
        },
        "resource_seq": farm.resource_seq,
        "audit_seq": farm.audit_seq,
    }


def _restore_state(farm: Farm, checkpoint: Dict[str, Any]) -> None:
    farm.now = checkpoint["now"]
    farm.inventory = dict(checkpoint["inventory"])
    farm.processed_requests = dict(checkpoint["processed_requests"])
    farm.permission_version = checkpoint["permission_version"]
    farm.owner_id = checkpoint["owner_id"]
    farm.acl = dict(checkpoint["acl"])
    farm.sessions = {
        session_id: replace(session)
        for session_id, session in checkpoint["sessions"].items()
    }
    farm.plots = {}
    for plot_id, (plot, crop) in checkpoint["plots"].items():
        restored_plot = replace(plot)
        restored_plot.crop = None if crop is None else replace(crop)
        farm.plots[plot_id] = restored_plot
    farm.channels = {
        channel_id: replace(
            channel,
            releases=[replace(release) for release in channel.releases],
        )
        for channel_id, channel in checkpoint["channels"].items()
    }
    farm.resources = {
        resource_id: replace(resource)
        for resource_id, resource in checkpoint["resources"].items()
    }
    farm.resource_seq = checkpoint["resource_seq"]
    farm.audit_seq = checkpoint["audit_seq"]


def harvest_transaction_rollback(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """带事务的收获：库存与地块状态同时生效，失败则整体回滚。

    关键字参数：
      * ``fail_step`` —— 注入失败点（``"inventory"`` / ``"plot"`` / ``"permission"``），
        用于验证回滚；缺省则正常提交。
      * ``request_id`` —— 收获请求 ID，重放的收获请求直接短路，杜绝双结算。
    """

    if len(args) == 1 and isinstance(args[0], (int, float)) and not kwargs:
        # 冒烟形态：默认农场 + 成熟作物的一次完整事务。
        farm = _as_farm(args[0])
        plot = next(iter(farm.plots.values()))
        _force_mature(farm, plot)
        farm.sessions["smoke-session"] = Session(
            user_id=farm.owner_id,
            permission_version=farm.permission_version,
            last_seq=-1,
        )
        return _harvest(
            farm,
            plot_id=plot.plot_id,
            session_id="smoke-session",
            user_id=farm.owner_id,
            seq=0,
            request_id="smoke-harvest",
            fail_step=None,
        )

    farm = _as_farm(kwargs.get("farm", args[0] if args else None))
    default_plot = sorted(farm.plots)[0]
    plot_id = kwargs.get(
        "plot_id", args[1] if len(args) >= 2 else default_plot
    )
    session_id = kwargs.get("session_id", "session-owner")
    user_id = kwargs.get("user_id", farm.owner_id)
    seq = int(kwargs.get("seq", 0))
    request_id = kwargs.get("request_id", f"harvest-{farm.farm_id}-{plot_id}-{seq}")
    fail_step = kwargs.get("fail_step")
    return _harvest(
        farm,
        plot_id=plot_id,
        session_id=session_id,
        user_id=user_id,
        seq=seq,
        request_id=request_id,
        fail_step=fail_step,
    )


def _harvest(
    farm: Farm,
    plot_id: str,
    session_id: str,
    user_id: str,
    seq: int,
    request_id: str,
    fail_step: Optional[str],
) -> Dict[str, Any]:
    with farm.lock:
        if request_id in farm.processed_requests:
            _audit(farm, farm.now, "harvest.replay_blocked", request_id=request_id)
            return {
                "committed": False,
                "rolled_back": False,
                "replay": True,
                "request_id": request_id,
                "yield": 0,
            }

        before_digest = _canonical_digest(farm)
        inventory_before = dict(farm.inventory)
        plot_snapshot = _plot_payload(farm, plot_id)

        try:
            with farm_transaction(farm, label=f"harvest:{plot_id}"):
                _require_permission(
                    farm, session_id, user_id, ACTION_HARVEST, seq, plot_id=plot_id
                )
                if fail_step == "permission":
                    raise TransactionFailed("注入失败：权限阶段")

                plot = farm.plots.get(plot_id)
                if plot is None:
                    raise FarmError(f"地块不存在: {plot_id}")
                crop = plot.crop
                if crop is None or not crop.alive or crop.stage != "mature":
                    raise FarmError("作物未成熟，无法收获")
                if plot.last_harvest_request == request_id:
                    raise FarmError("该地块已用同一请求结算过")

                yield_amount = 1
                if fail_step == "inventory":
                    # 库存写入后、地块写入前失败 —— 必须两边都不留痕迹。
                    farm.inventory[crop.kind] = farm.inventory.get(crop.kind, 0) + yield_amount
                    raise TransactionFailed("注入失败：库存写入后崩溃")

                farm.inventory[crop.kind] = farm.inventory.get(crop.kind, 0) + yield_amount
                plot.crop = None
                plot.touch()
                plot.last_harvest_request = request_id
                farm.processed_requests[request_id] = before_digest

                if fail_step == "plot":
                    raise TransactionFailed("注入失败：地块写入后崩溃")
        except TransactionFailed as exc:
            after_digest = _canonical_digest(farm)
            _audit(
                farm,
                farm.now,
                "harvest.rollback",
                plot_id=plot_id,
                request_id=request_id,
                error=str(exc),
            )
            return {
                "committed": False,
                "rolled_back": True,
                "replay": False,
                "request_id": request_id,
                "yield": 0,
                "error": str(exc),
                "digest_restored": after_digest == before_digest,
                "inventory_restored": farm.inventory == inventory_before,
                "plot_restored": _plot_payload(farm, plot_id) == plot_snapshot,
            }
        except PermissionDenied as exc:
            return {
                "committed": False,
                "rolled_back": True,
                "replay": False,
                "request_id": request_id,
                "yield": 0,
                "error": str(exc),
                "digest_restored": _canonical_digest(farm) == before_digest,
                "inventory_restored": farm.inventory == inventory_before,
                "plot_restored": _plot_payload(farm, plot_id) == plot_snapshot,
            }
        except FarmError as exc:
            # 业务前置条件失败（未成熟、地块不存在等）：事务已整体回滚。
            return {
                "committed": False,
                "rolled_back": True,
                "replay": False,
                "request_id": request_id,
                "yield": 0,
                "error": str(exc),
                "digest_restored": _canonical_digest(farm) == before_digest,
                "inventory_restored": farm.inventory == inventory_before,
                "plot_restored": _plot_payload(farm, plot_id) == plot_snapshot,
            }

        after_digest = _canonical_digest(farm)
        _audit(
            farm,
            farm.now,
            "harvest.commit",
            plot_id=plot_id,
            request_id=request_id,
            digest_before=before_digest,
            digest_after=after_digest,
        )
        return {
            "committed": True,
            "rolled_back": False,
            "replay": False,
            "request_id": request_id,
            "yield": 1,
            "digest_before": before_digest,
            "digest_after": after_digest,
        }


def _plot_payload(farm: Farm, plot_id: str) -> Any:
    plot = farm.plots[plot_id]
    crop = None if plot.crop is None else (
        plot.crop.kind,
        plot.crop.stage,
        plot.crop.growth,
        plot.crop.alive,
    )
    return plot.moisture, plot.version, plot.last_harvest_request, crop, plot.last_tick


def _force_mature(farm: Farm, plot: Plot) -> None:
    if plot.crop is None:
        plot.crop = Crop(kind="wheat", planted_at=farm.now, season_planted=_season_at(farm.now))
    plot.crop.growth = GROWTH_THRESHOLDS[-1]
    plot.crop.stage = "mature"
    plot.crop.alive = True
    plot.touch()


# ---------------------------------------------------------------------------
# 模拟主循环
# ---------------------------------------------------------------------------


def _advance_locked(farm: Farm, until: float) -> Tuple[List[Dict[str, Any]], float]:
    """把农场从 farm.now 确定性推进到 until，返回期间事件与实际推进时长。"""

    until = float(until)
    if until < farm.now:
        raise ValueError("目标时间早于当前时间：时钟不允许倒流")
    advanced = until - farm.now
    if advanced == 0:
        return [], 0.0

    all_events: List[Dict[str, Any]] = []

    # 季节切换可能落在推进区间内：按季节边界分段，逐段结算。
    boundaries = list(_season_boundaries_between(farm.now, until))
    cursor = farm.now
    for boundary in boundaries + [until]:
        segment_end = min(boundary, until)
        season = _season_at(cursor)

        # 1) 水分先拍快照再提交（修复 2）。
        snapshot = _snapshot_at(farm, segment_end)
        _apply_snapshot(farm, snapshot)

        # 2) 逐地块生长；干旱时间不累计（修复 1 的领域落地）。
        for plot_id in sorted(farm.plots):
            plot = farm.plots[plot_id]
            reading = snapshot.readings[plot_id]
            crop = plot.crop
            if crop is None or not crop.alive:
                continue
            result = growth_clock_normalize(
                crop.growth,
                segment_end - cursor,
                {"moisture": reading.moisture},
            )
            crop.growth = result["new_growth"]
            crop.stage = result["stage"]
            for event in result["events"]:
                all_events.append({"plot_id": plot_id, **event})

        # 3) 段末若恰好跨季，执行资源回收（修复 3）。
        #    先在旧季节的时间戳上回收，保证审计中的 from_season 准确，
        #    回收函数内部再把时钟推进到新季节起点。
        next_season = _season_at(segment_end)
        if next_season != season:
            season_resource_reclaim(farm, next_season)
        farm.now = segment_end
        cursor = segment_end

    farm.now = until
    for plot in farm.plots.values():
        plot.last_tick = until
    _audit(farm, until, "farm.advance", advanced=advanced, events=len(all_events))
    return all_events, advanced


def _snapshot_at(farm: Farm, now: float) -> MoistureSnapshot:
    saved = farm.now
    farm.now = now
    try:
        return moisture_snapshot(farm)
    finally:
        farm.now = saved


def _season_boundaries_between(start: float, end: float) -> List[float]:
    boundaries: List[float] = []
    cursor = (int(start // SEASON_LENGTH) + 1) * SEASON_LENGTH
    while cursor <= end + 1e-12:
        boundaries.append(cursor)
        cursor += SEASON_LENGTH
    return boundaries


def load_farm(*args: Any) -> Farm:
    """加载一座带两条地块、一条渠道的默认农场（也接受显式配置字典）。"""

    config = args[0] if args and isinstance(args[0], Mapping) else {}
    farm = Farm(farm_id=str(config.get("farm_id", "farm-0")))
    plot_ids = config.get("plot_ids", ("plot-1", "plot-2"))
    for plot_id in plot_ids:
        farm.plots[plot_id] = Plot(plot_id=plot_id, last_tick=0.0)
    channel_id = config.get("channel_id", "channel-1")
    target_plot = config.get("channel_plot", plot_ids[0])
    farm.channels[channel_id] = Channel(channel_id=channel_id, plot_id=target_plot)
    farm.owner_id = str(config.get("owner_id", "owner-1"))
    # 地主会话在加载时握手，版本与农场一致。
    farm.sessions["session-owner"] = Session(
        user_id=farm.owner_id, permission_version=0, last_seq=-1
    )
    if config.get("plant", True):
        first_plot = farm.plots[plot_ids[0]]
        first_plot.crop = Crop(
            kind=str(config.get("crop_kind", "wheat")),
            planted_at=0.0,
            season_planted=SEASON_SPRING,
        )
        first_plot.touch()
    _sync_season_resources(farm, SEASON_SPRING)
    _audit(farm, 0.0, "farm.load", farm_id=farm.farm_id)
    return farm


def plant_crop(
    farm: Farm,
    plot_id: str,
    kind: str,
    *,
    session_id: str,
    user_id: str,
    seq: int,
    hardy: bool = False,
) -> Dict[str, Any]:
    with farm.lock:
        _require_permission(farm, session_id, user_id, ACTION_PLANT, seq, plot_id)
        plot = farm.plots[plot_id]
        if plot.crop is not None and plot.crop.alive:
            raise FarmError(f"地块 {plot_id} 已有存活作物")
        plot.crop = Crop(
            kind=kind,
            planted_at=farm.now,
            hardy=hardy,
            season_planted=_season_at(farm.now),
        )
        plot.touch()
        _sync_season_resources(farm, _season_at(farm.now))
        _audit(farm, farm.now, "crop.plant", plot_id=plot_id, kind=kind)
        return {"plot_id": plot_id, "kind": kind, "at": farm.now}


def grow_crop(*args: Any) -> Dict[str, Any]:
    """在线生长入口：推进农场并返回生长事件（帧延迟时一次性确定性补算）。"""

    if len(args) == 1 and isinstance(args[0], (int, float)):
        farm = _as_farm(0)
        until = float(args[0])
    else:
        farm = _as_farm(args[0])
        until = float(args[1]) if len(args) >= 2 else farm.now + 1.0

    with farm.lock:
        before_stage = None
        plot_id = None
        if farm.plots:
            plot_id = sorted(farm.plots)[0]
            crop = farm.plots[plot_id].crop
            before_stage = None if crop is None else crop.stage
        events, advanced = _advance_locked(farm, until)
        return {
            "farm_id": farm.farm_id,
            "now": farm.now,
            "advanced": advanced,
            "season": _season_at(farm.now),
            "season_phase": _season_phase(farm.now),
            "events": tuple(events),
            "observed_plot": plot_id,
            "observed_stage": before_stage,
        }


def irrigate_plot(*args: Any) -> Dict[str, Any]:
    """开闸放水：水单异步推进，head_at 之后的帧快照才会把水计入地块。"""

    if len(args) == 1 and isinstance(args[0], (int, float)):
        farm = _as_farm(0)
        plot_id = sorted(farm.plots)[0]
        amount = 30.0
        travel_days = float(args[0])
    else:
        farm = _as_farm(args[0])
        plot_id = str(args[1]) if len(args) >= 2 else sorted(farm.plots)[0]
        amount = float(args[2]) if len(args) >= 3 else 30.0
        travel_days = float(args[3]) if len(args) >= 4 else 1.0

    with farm.lock:
        channel = next(
            (candidate for candidate in farm.channels.values() if candidate.plot_id == plot_id),
            None,
        )
        if channel is None:
            raise FarmError(f"地块 {plot_id} 没有连接渠道")
        release_id = f"rel-{farm.farm_id}-{len(channel.releases) + 1}"
        head_at = farm.now + max(0.0, travel_days)
        channel.releases.append(
            WaterRelease(
                release_id=release_id,
                amount=amount,
                opened_at=farm.now,
                head_at=head_at,
            )
        )
        _audit(
            farm,
            farm.now,
            "irrigate.open",
            channel_id=channel.channel_id,
            plot_id=plot_id,
            release_id=release_id,
            amount=amount,
            head_at=head_at,
        )
        return {
            "release_id": release_id,
            "channel_id": channel.channel_id,
            "plot_id": plot_id,
            "amount": amount,
            "opened_at": farm.now,
            "head_at": head_at,
            "arrived": False,  # 异步：本帧绝不提前入账
        }


def present_farm(*args: Any) -> Dict[str, Any]:
    """生成表现层视图：季节资源齐备、无枯株遮挡、读数来自不可变快照。"""

    if len(args) == 1 and isinstance(args[0], (int, float)):
        farm = _as_farm(args[0])
    else:
        farm = _as_farm(args[0] if args else None)

    with farm.lock:
        season = _season_at(farm.now)
        # 若时间已经跨入新季节而尚未回收，先补做回收。
        stale = [
            resource.resource_id
            for resource in farm.resources.values()
            if not resource.released and resource.season != season
        ]
        if stale:
            season_resource_reclaim(farm, season)
        snapshot = moisture_snapshot(farm)
        visuals: Dict[str, Dict[str, Any]] = {}
        for plot_id in sorted(farm.plots):
            plot = farm.plots[plot_id]
            resource = next(
                (
                    candidate
                    for candidate in farm.resources.values()
                    if not candidate.released
                    and candidate.owner_plot_id == plot_id
                    and candidate.season == season
                ),
                None,
            )
            crop = plot.crop
            visuals[plot_id] = {
                "resource_id": None if resource is None else resource.resource_id,
                "model_season": season,
                "crop_kind": None if crop is None or not crop.alive else crop.kind,
                "stage": None if crop is None or not crop.alive else crop.stage,
                "moisture": snapshot.readings[plot_id].moisture,
                "dry": snapshot.readings[plot_id].dry,
            }
        return {
            "farm_id": farm.farm_id,
            "now": farm.now,
            "season": season,
            "season_phase": _season_phase(farm.now),
            "visuals": MappingProxyType(dict(visuals)),
            "snapshot_taken_at": snapshot.taken_at,
            "live_resource_count": sum(
                1 for resource in farm.resources.values() if not resource.released
            ),
            "occluding_corpses": tuple(
                plot.plot_id
                for plot in farm.plots.values()
                if plot.crop is not None and not plot.crop.alive
            ),
        }


def validate_farm(*args: Any) -> Dict[str, Any]:
    """结构与领域不变量校验。"""

    farm = _as_farm(args[0] if args else None)
    violations: List[str] = []
    with farm.lock:
        for plot in farm.plots.values():
            if not 0.0 <= plot.moisture <= MOISTURE_MAX:
                violations.append(f"{plot.plot_id}: 湿度越界 {plot.moisture}")
            if plot.crop is not None:
                if plot.crop.growth < 0:
                    violations.append(f"{plot.plot_id}: 生长时间为负")
                if plot.crop.stage not in STAGE_INDEX:
                    violations.append(f"{plot.plot_id}: 未知阶段 {plot.crop.stage}")
                if not plot.crop.alive and _season_at(farm.now) == SEASON_SPRING:
                    violations.append(f"{plot.plot_id}: 春季仍残留枯死株")
        for channel in farm.channels.values():
            if channel.plot_id not in farm.plots:
                violations.append(f"{channel.channel_id}: 渠道指向不存在的地块")
            for release in channel.releases:
                if release.head_at < release.opened_at:
                    violations.append(f"{release.release_id}: 水头早于开闸时间")
        for resource in farm.resources.values():
            if not resource.released and resource.season not in SEASONS:
                violations.append(f"{resource.resource_id}: 未知季节资源")
        season = _season_at(farm.now)
        for resource in farm.resources.values():
            if not resource.released and resource.season != season:
                violations.append(f"{resource.resource_id}: 跨季资源未回收")
        for session in farm.sessions.values():
            if session.permission_version > farm.permission_version:
                violations.append(f"会话 {session.user_id}: 权限版本超前")
        return {
            "valid": not violations,
            "violations": tuple(violations),
            "plot_count": len(farm.plots),
            "channel_count": len(farm.channels),
            "season": season,
        }


def metrics_farm(*args: Any) -> Dict[str, Any]:
    farm = _as_farm(args[0] if args else None)
    with farm.lock:
        crops = [plot.crop for plot in farm.plots.values() if plot.crop is not None]
        alive = [crop for crop in crops if crop.alive]
        mature = [crop for crop in alive if crop.stage == "mature"]
        return {
            "farm_id": farm.farm_id,
            "now": farm.now,
            "season": _season_at(farm.now),
            "plots": len(farm.plots),
            "crops": len(crops),
            "alive_crops": len(alive),
            "mature_crops": len(mature),
            "average_moisture": (
                sum(plot.moisture for plot in farm.plots.values()) / len(farm.plots)
                if farm.plots
                else 0.0
            ),
            "inventory": dict(farm.inventory),
            "live_resources": sum(
                1 for resource in farm.resources.values() if not resource.released
            ),
            "released_resources": sum(
                1 for resource in farm.resources.values() if resource.released
            ),
            "processed_requests": len(farm.processed_requests),
            "permission_version": farm.permission_version,
            "audit_count": len(farm.audits),
        }


def audit_farm(*args: Any) -> Dict[str, Any]:
    farm = _as_farm(args[0] if args else None)
    with farm.lock:
        return {
            "farm_id": farm.farm_id,
            "count": len(farm.audits),
            "entries": tuple(
                {
                    "seq": entry.seq,
                    "at": entry.at,
                    "event": entry.event,
                    "detail": dict(entry.detail),
                }
                for entry in farm.audits
            ),
        }


def fallback_farm(*args: Any) -> Dict[str, Any]:
    """降级入口：任何输入都不抛异常，返回可用的最小农场与降级标记。"""

    try:
        farm = _as_farm(args[0] if args else None)
    except (TypeError, ValueError):
        farm = Farm(farm_id="fallback", degraded=True)
        farm.plots["plot-1"] = Plot(plot_id="plot-1")
        farm.owner_id = "owner-fallback"
        farm.sessions["session-owner"] = Session(
            user_id=farm.owner_id, permission_version=0
        )
        _sync_season_resources(farm, SEASON_SPRING)
    return {
        "farm_id": farm.farm_id,
        "degraded": farm.degraded,
        "available": True,
        "plot_count": len(farm.plots),
        "season": _season_at(farm.now),
        "owner_id": farm.owner_id,
    }


def determinism_farm(*args: Any) -> Dict[str, Any]:
    """同一脚本场景跑两遍，摘要/阶段/库存必须逐位一致。"""

    horizon = float(args[0]) if args and isinstance(args[0], (int, float)) else 30.0

    def run() -> Dict[str, Any]:
        farm = load_farm()
        # 播种后立刻灌溉一次，渠道 1 日后到水。
        irrigate_plot(farm, "plot-1", 30.0, 1.0)
        grow_crop(farm, horizon)
        return {
            "digest": _canonical_digest(farm),
            "stages": {
                plot_id: (None if plot.crop is None else plot.crop.stage)
                for plot_id, plot in sorted(farm.plots.items())
            },
            "moisture": {
                plot_id: round(plot.moisture, 9)
                for plot_id, plot in sorted(farm.plots.items())
            },
            "inventory": dict(farm.inventory),
            "season": _season_at(farm.now),
        }

    first = run()
    second = run()
    return {
        "deterministic": first == second,
        "runs": (first, second),
        "horizon": horizon,
    }
