"""六个修复点的专项回归测试。

与仓库自带的契约测试互补：这里按题目描述的故障场景逐一构造复现，
验证修复后的领域行为，而不仅是“返回非 None”。
"""

import threading

import pytest

import game.farm as mod
from game.farm import (
    ACTION_HARVEST,
    GROWTH_STAGES,
    MOISTURE_MAX,
    MOISTURE_WILTING,
    SEASON_AUTUMN,
    SEASON_SPRING,
    SEASON_SUMMER,
    SEASON_WINTER,
    Farm,
    Session,
    _canonical_digest,
    load_farm,
)


# ---------------------------------------------------------------------------
# 修复 1：生长时钟归一
# ---------------------------------------------------------------------------


class TestGrowthClockNormalize:
    def test_framerate_independence(self):
        """分钟 tick 延迟后一次性补算，与逐帧小步推进的最终状态一致。"""
        total = 18.0
        one_big_step = mod.growth_clock_normalize(0.0, total, MOISTURE_MAX)

        growth = 0.0
        merged = None
        for _ in range(18):
            merged = mod.growth_clock_normalize(growth, 1.0, MOISTURE_MAX)
            growth = merged["new_growth"]

        assert merged["new_growth"] == pytest.approx(one_big_step["new_growth"])
        assert merged["stage"] == one_big_step["stage"] == "mature"

    def test_stage_events_deduped_and_ordered(self):
        """跨帧跳变时，开花与结果等事件每阶段至多一次且按相位排序。"""
        result = mod.growth_clock_normalize(0.0, 18.0, MOISTURE_MAX)
        stages = [event["stage"] for event in result["events"]]
        assert stages == ["sprout", "vegetative", "flowering", "fruiting", "mature"]
        assert len(stages) == len(set(stages))
        thresholds = [event["at_growth"] for event in result["events"]]
        assert thresholds == sorted(thresholds)

    def test_drought_pauses_growth(self):
        """湿度低于萎蔫点时，真实时间流逝但生长时间不累计。"""
        wet = mod.growth_clock_normalize(0.0, 5.0, MOISTURE_MAX)
        dry = mod.growth_clock_normalize(0.0, 5.0, MOISTURE_WILTING - 1)
        assert wet["new_growth"] == pytest.approx(5.0)
        assert dry["new_growth"] == 0.0
        assert dry["dry"] is True
        assert dry["events"] == []

    def test_negative_elapsed_rejected(self):
        with pytest.raises(ValueError):
            mod.growth_clock_normalize(0.0, -1.0, MOISTURE_MAX)


# ---------------------------------------------------------------------------
# 修复 2：水分输运快照
# ---------------------------------------------------------------------------


class TestMoistureSnapshot:
    def test_water_not_credited_before_head_arrives(self):
        """渠道异步放水：水头抵达前，地块仍按干旱处理。"""
        farm = load_farm()
        plot = farm.plots["plot-1"]
        plot.moisture = 10.0  # 开局即干旱
        plot.last_tick = 0.0

        ticket = mod.irrigate_plot(farm, "plot-1", 40.0, 3.0)
        assert ticket["arrived"] is False
        assert ticket["head_at"] == 3.0

        # 第 2 日：水头还在半路，地块依旧干旱，放水单保持 pending。
        early = mod.moisture_snapshot(farm, 2.0)
        reading = early.readings["plot-1"]
        assert reading.irrigated == 0.0
        assert reading.arrived_release_ids == ()
        assert reading.dry is True
        assert ticket["release_id"] in early.pending_release_ids

    def test_water_credited_from_frozen_snapshot_when_head_arrives(self):
        """水头抵达后的那一帧，快照把水一次性计入且地块解除干旱。"""
        farm = load_farm()
        plot = farm.plots["plot-1"]
        plot.moisture = 10.0
        plot.last_tick = 0.0

        ticket = mod.irrigate_plot(farm, "plot-1", 40.0, 3.0)
        snapshot = mod.moisture_snapshot(farm, 3.0)
        reading = snapshot.readings["plot-1"]
        assert ticket["release_id"] in reading.arrived_release_ids
        assert reading.irrigated == 40.0
        assert reading.dry is False
        # 蒸发 1.5/日 * 3 日 = 4.5；10 - 4.5 + 40 = 45.5
        assert reading.moisture == pytest.approx(45.5)

    def test_snapshot_is_immutable(self):
        """帧内后续写入无法污染已拍摄的读数。"""
        farm = load_farm()
        snapshot = mod.moisture_snapshot(farm, 1.0)
        farm.plots["plot-1"].moisture = 0.0
        with pytest.raises(TypeError):
            snapshot.readings["plot-1"] = None  # type: ignore[index]
        assert snapshot.readings["plot-1"].moisture > 0.0

    def test_consumed_release_not_double_counted(self):
        farm = load_farm()
        farm.plots["plot-1"].moisture = 50.0
        farm.plots["plot-1"].last_tick = 0.0
        ticket = mod.irrigate_plot(farm, "plot-1", 20.0, 1.0)
        first = mod.moisture_snapshot(farm, 1.0)
        mod._apply_snapshot(farm, first)
        second = mod.moisture_snapshot(farm, 2.0)
        assert ticket["release_id"] not in second.readings["plot-1"].arrived_release_ids
        assert second.readings["plot-1"].irrigated == 0.0


# ---------------------------------------------------------------------------
# 修复 3：季节资源回收
# ---------------------------------------------------------------------------


class TestSeasonResourceReclaim:
    def test_winter_kill_and_old_visuals_released(self):
        farm = load_farm()
        plot = farm.plots["plot-1"]
        assert plot.crop is not None and plot.crop.hardy is False

        report = mod.season_resource_reclaim(farm, SEASON_WINTER)
        assert plot.crop.alive is False
        assert "plot-1" in report["killed"]
        # 春季作物资源全部回收，没有跨季泄漏。
        assert report["leaked"] == ()
        assert all(
            resource.released or resource.season == SEASON_WINTER
            for resource in farm.resources.values()
        )

    def test_spring_clears_corpse_before_new_seedling(self):
        """春季田里不能再站着冬季枯株遮挡新苗。"""
        farm = load_farm()
        mod.season_resource_reclaim(farm, SEASON_WINTER)
        assert farm.plots["plot-1"].crop is not None  # 冬季仍保留枯死占位
        mod.season_resource_reclaim(farm, SEASON_SPRING)
        assert farm.plots["plot-1"].crop is None

        view = mod.present_farm(farm)
        assert view["occluding_corpses"] == ()
        assert view["visuals"]["plot-1"]["resource_id"] is not None
        assert view["visuals"]["plot-1"]["model_season"] == SEASON_SPRING

    def test_repeated_season_switches_have_no_live_foreign_resources(self):
        farm = load_farm()
        for season in (SEASON_SUMMER, SEASON_AUTUMN, SEASON_WINTER, SEASON_SPRING):
            mod.season_resource_reclaim(farm, season)
        live = [r for r in farm.resources.values() if not r.released]
        assert {resource.season for resource in live} == {SEASON_SPRING}
        # 每个地块在当前季节至多一个存活实例。
        owners = [resource.owner_plot_id for resource in live]
        assert len(owners) == len(set(owners))


# ---------------------------------------------------------------------------
# 修复 4：离线补算幂等
# ---------------------------------------------------------------------------


class TestOfflineGrowthIdempotent:
    def test_replayed_request_is_short_circuited(self):
        farm = load_farm()
        first = mod.offline_growth_idempotent(farm, 12.0, "req-1")
        second = mod.offline_growth_idempotent(farm, 12.0, "req-1")
        assert first["applied"] is True
        assert second["applied"] is False and second["replay"] is True
        assert first["digest_after"] == second["digest"]

    def test_concurrent_duplicate_requests_apply_once(self):
        farm = load_farm()
        results = []

        def worker():
            results.append(mod.offline_growth_idempotent(farm, 12.0, "req-once"))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert sum(1 for item in results if item["applied"]) == 1
        assert sum(1 for item in results if item["replay"]) == 7

    def test_offline_then_harvest_not_settled_twice(self):
        """离线补算与在线收获写同一块地，收获只能结算一次。"""
        farm = load_farm()
        mod.offline_growth_idempotent(farm, 18.0, "offline-1")
        assert farm.plots["plot-1"].crop.stage == "mature"

        ok = mod.harvest_transaction_rollback(
            farm=farm,
            plot_id="plot-1",
            session_id="session-owner",
            user_id=farm.owner_id,
            seq=0,
            request_id="harvest-1",
        )
        assert ok["committed"] is True
        assert farm.inventory == {"wheat": 1}
        assert farm.plots["plot-1"].crop is None

        replay = mod.harvest_transaction_rollback(
            farm=farm,
            plot_id="plot-1",
            session_id="session-owner",
            user_id=farm.owner_id,
            seq=1,
            request_id="harvest-1",
        )
        assert replay["replay"] is True and replay["committed"] is False
        assert farm.inventory == {"wheat": 1}


# ---------------------------------------------------------------------------
# 修复 5：权限版本校验
# ---------------------------------------------------------------------------


class TestPermissionVersionCheck:
    def test_owner_allowed_visitor_denied_write(self):
        farm = load_farm()
        allowed = mod.permission_version_check(
            farm, "session-owner", farm.owner_id, ACTION_HARVEST, 0
        )
        assert allowed["allowed"] is True

        denied = mod.permission_version_check(
            farm, "session-guest", "guest-1", ACTION_HARVEST, 0,
        )
        # 未注册会话直接拒绝；握手注册后角色为 none，写操作仍拒绝。
        assert denied["allowed"] is False
        farm.sessions["session-guest"] = Session(
            user_id="guest-1", permission_version=farm.permission_version
        )
        registered = mod.permission_version_check(
            farm, "session-guest", "guest-1", ACTION_HARVEST, 0
        )
        assert registered["allowed"] is False
        assert "not_owner" in registered["reasons"]

    def test_out_of_order_sequence_rejected(self):
        farm = load_farm()
        assert mod.permission_version_check(
            farm, "session-owner", farm.owner_id, ACTION_HARVEST, 5
        )["allowed"]
        stale = mod.permission_version_check(
            farm, "session-owner", farm.owner_id, ACTION_HARVEST, 5
        )
        assert stale["allowed"] is False
        assert "sequence_out_of_order" in stale["reasons"]

    def test_ownership_transfer_invalidates_cached_sessions(self):
        """地主变更后，旧会话（含原地主访客）的缓存权限立即失效。"""
        farm = load_farm()
        mod.transfer_ownership(
            farm,
            "owner-2",
            session_id="session-owner",
            user_id="owner-1",
            seq=0,
        )
        assert farm.permission_version == 1

        stale = mod.permission_version_check(
            farm, "session-owner", "owner-1", ACTION_HARVEST, 1
        )
        assert stale["allowed"] is False
        assert "stale_permission_version" in stale["reasons"]

        # 新地主重新握手后可以操作。
        farm.sessions["session-new"] = Session(
            user_id="owner-2", permission_version=farm.permission_version
        )
        fresh = mod.permission_version_check(
            farm, "session-new", "owner-2", ACTION_HARVEST, 0
        )
        assert fresh["allowed"] is True


# ---------------------------------------------------------------------------
# 修复 6：收获事务回滚
# ---------------------------------------------------------------------------


class TestHarvestTransactionRollback:
    def test_successful_harvest_updates_inventory_and_plot(self):
        farm = load_farm()
        mod.grow_crop(farm, 18.0)
        result = mod.harvest_transaction_rollback(
            farm=farm,
            plot_id="plot-1",
            session_id="session-owner",
            user_id=farm.owner_id,
            seq=0,
            request_id="h-1",
        )
        assert result["committed"] is True
        assert farm.inventory["wheat"] == 1
        assert farm.plots["plot-1"].crop is None

    def test_inventory_failure_rolls_back_everything(self):
        farm = load_farm()
        mod.grow_crop(farm, 18.0)
        before = _canonical_digest(farm)
        result = mod.harvest_transaction_rollback(
            farm=farm,
            plot_id="plot-1",
            session_id="session-owner",
            user_id=farm.owner_id,
            seq=0,
            request_id="h-2",
            fail_step="inventory",
        )
        assert result["rolled_back"] is True and result["committed"] is False
        assert result["digest_restored"] is True
        assert farm.inventory == {}
        assert farm.plots["plot-1"].crop is not None
        assert farm.plots["plot-1"].crop.stage == "mature"
        assert "h-2" not in farm.processed_requests
        assert _canonical_digest(farm) == before

    def test_plot_failure_rolls_back_inventory_too(self):
        farm = load_farm()
        mod.grow_crop(farm, 18.0)
        result = mod.harvest_transaction_rollback(
            farm=farm,
            plot_id="plot-1",
            session_id="session-owner",
            user_id=farm.owner_id,
            seq=0,
            request_id="h-3",
            fail_step="plot",
        )
        assert result["rolled_back"] is True
        assert result["inventory_restored"] is True
        assert result["plot_restored"] is True
        assert farm.inventory == {}

    def test_permission_failure_rolls_back(self):
        farm = load_farm()
        mod.grow_crop(farm, 18.0)
        before = _canonical_digest(farm)
        result = mod.harvest_transaction_rollback(
            farm=farm,
            plot_id="plot-1",
            session_id="session-owner",
            user_id="owner-1",
            seq=99,
            request_id="h-4",
            fail_step="permission",
        )
        assert result["rolled_back"] is True
        assert _canonical_digest(farm) == before

    def test_unmatured_crop_cannot_be_harvested(self):
        farm = load_farm()  # 作物还在 seed
        result = mod.harvest_transaction_rollback(
            farm=farm,
            plot_id="plot-1",
            session_id="session-owner",
            user_id=farm.owner_id,
            seq=0,
            request_id="h-5",
        )
        assert result["committed"] is False
        assert farm.inventory == {}
        assert farm.plots["plot-1"].crop is not None


# ---------------------------------------------------------------------------
# 端到端与其余入口
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_drought_blocks_growth_until_irrigation_arrives(self):
        """生长时钟 + 水分快照联动：旱情解除后作物才继续生长。"""
        farm = load_farm()
        farm.plots["plot-1"].moisture = 5.0
        farm.plots["plot-1"].last_tick = 0.0

        mod.grow_crop(farm, 2.0)
        assert farm.plots["plot-1"].crop.growth == pytest.approx(0.0)

        mod.irrigate_plot(farm, "plot-1", 60.0, 0.0)
        mod.grow_crop(farm, 6.0)
        # 水到之后的 4 个游戏日全部计入有效生长。
        assert farm.plots["plot-1"].crop.growth == pytest.approx(4.0)
        assert farm.plots["plot-1"].crop.stage == "sprout"

    def test_determinism_runs_are_identical(self):
        report = mod.determinism_farm(30.0)
        assert report["deterministic"] is True

    def test_validate_clean_farm(self):
        farm = load_farm()
        assert mod.validate_farm(farm)["valid"] is True

    def test_validate_detects_foreign_season_resource(self):
        farm = load_farm()
        farm.now = 95.0  # 已进入夏季但未触发回收
        result = mod.validate_farm(farm)
        assert result["valid"] is False
        assert any("跨季资源未回收" in item for item in result["violations"])

    def test_fallback_never_raises(self):
        assert mod.fallback_farm(1)["available"] is True
        assert mod.fallback_farm(object())["available"] is True

    def test_metrics_and_audit_shape(self):
        farm = load_farm()
        mod.grow_crop(farm, 3.0)
        metrics = mod.metrics_farm(farm)
        assert metrics["plots"] == 2 and metrics["alive_crops"] == 1
        audit = mod.audit_farm(farm)
        assert audit["count"] > 0 and audit["entries"][-1]["event"]

    def test_all_public_entries_smoke(self):
        """仓库契约：每个公开入口以单整数调用都返回非 None。"""
        names = [
            "growth_clock_normalize",
            "moisture_snapshot",
            "season_resource_reclaim",
            "offline_growth_idempotent",
            "permission_version_check",
            "harvest_transaction_rollback",
            "load_farm",
            "grow_crop",
            "irrigate_plot",
            "present_farm",
            "validate_farm",
            "metrics_farm",
            "audit_farm",
            "fallback_farm",
            "determinism_farm",
        ]
        for name in names:
            assert getattr(mod, name)(1) is not None, name
