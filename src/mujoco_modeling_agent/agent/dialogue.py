"""Text-only Chinese multi-step natural language dialogue agent (NO TTS)."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from mujoco_modeling_agent.control.controller import RobotController

SUPPORTED_PROVIDERS = ("offline", "deepseek", "openai", "ollama")


def _load_dotenv(env_path: Optional[Path] = None) -> None:
    """Load KEY=VALUE pairs from project .env into os.environ without overwriting existing vars."""
    path = env_path or (Path(__file__).resolve().parents[3] / ".env")
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


def _resolve_provider_config(
    provider: str, model_override: Optional[str] = None
) -> tuple[str, str, str]:
    """Return (base_url, model, api_key) for the given LLM provider."""
    p = provider.strip().lower()
    if p == "deepseek":
        return (
            os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            model_override or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
            os.environ.get("DEEPSEEK_API_KEY", ""),
        )
    if p == "openai":
        return (
            os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model_override or os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            os.environ.get("OPENAI_API_KEY", ""),
        )
    if p == "ollama":
        return (
            os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            model_override or os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
            os.environ.get("OLLAMA_API_KEY", "ollama"),
        )
    raise ValueError(f"不支持的模型后端: {provider}")


def _build_tool_specs() -> list[dict[str, Any]]:
    """Build OpenAI-compatible JSON Schema tool specifications for all 11 controller actions."""
    specs = [
        (
            "read_robot_state",
            "读取机器人当前状态，包括底盘位置/朝向、ToF测距、机械臂关节角、夹持物体、3S电池剩余电量与安全标志。",
            {"type": "object", "properties": {}},
        ),
        (
            "scan_scene",
            "扫描桌面环境中的可抓取物体、目标放置区域和障碍物及其距离与方位角。",
            {"type": "object", "properties": {}},
        ),
        (
            "move_base",
            "控制底盘直线前进(正数)或后退(负数)指定距离(米)。移动前会自动收臂防倾翻，遇到障碍物会自动刹停。",
            {
                "type": "object",
                "properties": {
                    "distance_m": {"type": "number", "description": "移动距离(米)，正数前进，负数后退"},
                    "speed_m_s": {"type": "number", "description": "移动速度(米/秒)，默认 0.22"},
                },
                "required": ["distance_m"],
            },
        ),
        (
            "turn_base",
            "控制底盘原地左转(正数)或右转(负数)指定角度(度)。",
            {
                "type": "object",
                "properties": {
                    "angle_deg": {"type": "number", "description": "旋转角度(度)，正数左转，负数右转"},
                },
                "required": ["angle_deg"],
            },
        ),
        (
            "pick_object",
            "自动对准并靠近目标物体，使用4轴机械臂逆解与夹爪抓起物体。",
            {
                "type": "object",
                "properties": {
                    "object_name": {
                        "type": "string",
                        "description": "目标物体名称，可选: red_cube/红色方块, green_cylinder/绿色圆柱, yellow_cube/黄色方块",
                    },
                },
                "required": ["object_name"],
            },
        ),
        (
            "place_object",
            "将当前夹持的物体运送并放置到指定目标区域。",
            {
                "type": "object",
                "properties": {
                    "target_name": {
                        "type": "string",
                        "description": "目标放置区域，可选: blue_pad/蓝色垫子, home_pad/原点区域，默认 blue_pad",
                    },
                },
            },
        ),
        (
            "set_arm_preset",
            "切换4轴机械臂预设姿态。",
            {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["home", "stow", "carry", "ready"],
                        "description": "预设姿态名称",
                    },
                },
                "required": ["preset"],
            },
        ),
        (
            "set_gripper",
            "控制二指夹爪张开或闭合。",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["open", "close"],
                        "description": "夹爪动作: open(张开) 或 close(闭合)",
                    },
                },
                "required": ["action"],
            },
        ),
        (
            "set_battery_level",
            "设置仿真3S锂电池剩余电量百分比(0~100)，仅用于测试低电量告警和保护。",
            {
                "type": "object",
                "properties": {
                    "soc_pct": {"type": "number", "description": "电量百分比 (0~100)"},
                },
                "required": ["soc_pct"],
            },
        ),
        (
            "emergency_stop",
            "立即触发急停，切断底盘和机械臂动力输出。",
            {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "触发急停的原因说明"},
                },
            },
        ),
        (
            "reset_fault",
            "尝试解除急停或安全故障状态（若仍处于低电量保护则拒绝复位）。",
            {"type": "object", "properties": {}},
        ),
        (
            "list_modeling_options",
            "列出 MuJoCo 可选建模方式（mesh 精细网格 / primitive 原语 / 场景模板）及当前动态建模物体。",
            {"type": "object", "properties": {}},
        ),
        (
            "add_modeled_object",
            "在 MuJoCo 场景中动态建模并添加一个新物体，支持 mesh（精细STL网格）或 primitive（原语）两种方式。",
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "唯一英文标识，如 purple_cube"},
                    "label_cn": {"type": "string", "description": "中文名称，如 紫色方块"},
                    "kind": {"type": "string", "enum": ["graspable", "obstacle", "pad"]},
                    "modeling_mode": {"type": "string", "enum": ["mesh", "primitive"]},
                    "shape": {
                        "type": "string",
                        "description": "mesh可选 chamfered_cube/canister/crate；primitive可选 box/cylinder/sphere/capsule",
                    },
                    "x_m": {"type": "number", "description": "世界X坐标(m)，[-1.0, 1.0]"},
                    "y_m": {"type": "number", "description": "世界Y坐标(m)，[-1.0, 1.0]"},
                    "size_m": {"type": "number", "description": "特征半尺寸/半径(m)，默认 0.019"},
                    "color": {"type": "string", "description": "颜色，如 red/blue/green/yellow/purple/orange/cyan/gray"},
                },
                "required": ["name"],
            },
        ),
        (
            "remove_modeled_object",
            "从 MuJoCo 场景中移除指定的动态建模物体。",
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "物体英文名或中文名"},
                },
                "required": ["name"],
            },
        ),
        (
            "apply_scene_template",
            "一键切换 MuJoCo 场景建模模板：default(标准桌面) / sorting_station(多工件分拣工位) / obstacle_course(避障测试通道)。",
            {
                "type": "object",
                "properties": {
                    "template_name": {
                        "type": "string",
                        "enum": ["default", "sorting_station", "obstacle_course"],
                    },
                },
                "required": ["template_name"],
            },
        ),
    ]
    return [
        {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}
        for name, desc, params in specs
    ]


def _parse_distance_m(clause: str) -> Optional[float]:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(米|m|厘米|公分|cm)", clause, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("厘米", "公分", "cm"):
        val /= 100.0
    return val


def _parse_angle_deg(clause: str) -> Optional[float]:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:度|deg|°)?", clause, re.IGNORECASE)
    if not m:
        return None
    return float(m.group(1))


class DialogueAgent:
    """Executes multi-step Chinese text commands via offline parser or OpenAI-compatible LLM."""

    def __init__(
        self,
        controller: RobotController,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.controller = controller
        _load_dotenv()

        if provider is not None:
            chosen = provider.strip().lower()
        elif os.environ.get("ROBOT_LLM_PROVIDER", "").strip():
            chosen = os.environ["ROBOT_LLM_PROVIDER"].strip().lower()
        elif os.environ.get("OPENAI_API_KEY") and os.environ.get("USE_LLM_AGENT", "0") == "1":
            chosen = "openai"
        else:
            chosen = "offline"

        if chosen not in SUPPORTED_PROVIDERS:
            raise ValueError(f"不支持的模型后端 '{chosen}'，可选: {', '.join(SUPPORTED_PROVIDERS)}")

        self.provider: str = chosen
        self.model: Optional[str] = model

    def set_provider(self, provider: str, model: Optional[str] = None) -> str:
        """Switch the active dialogue backend at runtime."""
        chosen = provider.strip().lower()
        if chosen not in SUPPORTED_PROVIDERS:
            return f"不支持的模型后端 '{provider}'，可选: {', '.join(SUPPORTED_PROVIDERS)}"
        self.provider = chosen
        self.model = model
        if chosen in ("deepseek", "openai"):
            _, resolved_model, api_key = _resolve_provider_config(chosen, model)
            if not api_key:
                env_name = "DEEPSEEK_API_KEY" if chosen == "deepseek" else "OPENAI_API_KEY"
                return f"已切换到 {chosen} ({resolved_model})，但未检测到 {env_name}，实际调用时将回退到离线模式。"
        return f"当前模型后端已切换为: {self.describe_provider()}"

    def describe_provider(self) -> str:
        """Return a human-readable Chinese description of the active provider and model."""
        if self.provider == "offline":
            return "offline (离线规则解析)"
        _, resolved_model, _ = _resolve_provider_config(self.provider, self.model)
        return f"{self.provider} ({resolved_model})"

    def handle_text(self, user_text: str) -> str:
        text = user_text.strip()
        if not text:
            return "请输入控制指令，例如：往前走40厘米，左转90度，把红色方块抓起来放到蓝色垫子上。"

        if self.provider != "offline":
            return self._handle_with_llm(text)
        return self._handle_offline(text)

    def _handle_offline(self, text: str) -> str:
        # Split compound Chinese sentence into ordered steps
        raw_clauses = re.split(r"[，,。；;！!、\n]|然后|接着|再|顺便|并且|并", text)
        clauses = [c.strip() for c in raw_clauses if c.strip()]
        reports: list[str] = []

        for clause in clauses:
            res_msg = self._execute_clause(clause)
            if res_msg:
                reports.append(res_msg)
                # Stop remaining steps if safety/obstacle halted motion
                if any(flag in res_msg for flag in ("自动刹停", "禁止前进", "禁止运动", "保护", "触发急停")):
                    break

        if not reports:
            return (
                "暂未识别该指令。你可以这样说：\n"
                "- 往前走50厘米 / 后退30厘米 / 左转90度 / 右转45度\n"
                "- 看看前面有什么 / 扫描桌面\n"
                "- 把红色方块抓起来放到蓝色垫子上\n"
                "- 收臂 / 张开夹爪 / 闭合夹爪 / 急停 / 解除故障\n"
                "- 还有多少电 / 查看状态 / 设置电量8%"
            )
        return "\n".join(f"{i + 1}. {msg}" for i, msg in enumerate(reports))

    def _try_modeling_clause(self, clause: str) -> Optional[str]:
        if any(k in clause for k in ("建模方式", "建模选项", "怎么建模", "有哪些模型")):
            opts = self.controller.list_modeling_options()
            modes = "；".join(f"{m['id']}({m['label']})" for m in opts["modeling_modes"])
            tpls = "、".join(t["id"] for t in opts["templates"])
            return f"可选 MuJoCo 建模方式：{modes}；预设场景模板：{tpls}。"

        if any(k in clause for k in ("模板", "分拣工位", "分拣场景", "避障通道", "重置场景", "清空模型")):
            if "分拣" in clause:
                return self.controller.apply_scene_template("sorting_station").message
            if "避障" in clause:
                return self.controller.apply_scene_template("obstacle_course").message
            if any(k in clause for k in ("默认", "标准", "重置", "清空")):
                return self.controller.apply_scene_template("default").message

        m_rm = re.search(r"(?:删除|移除|去掉)\s*([a-zA-Z0-9_\u4e00-\u9fff]+)", clause)
        if m_rm:
            return self.controller.remove_modeled_object(m_rm.group(1)).message

        is_add = any(k in clause for k in ("建模", "放一个", "建一个", "加一个", "新增", "添加一个"))
        if not is_add:
            return None

        # Parse modeling mode
        mode = "primitive" if any(k in clause for k in ("原语", "基础", "primitive")) else "mesh"

        # Parse color
        color_map = [
            ("紫色", "purple", "紫"),
            ("紫", "purple", "紫"),
            ("蓝色", "blue", "蓝"),
            ("蓝", "blue", "蓝"),
            ("红色", "red", "红"),
            ("红", "red", "红"),
            ("绿色", "green", "绿"),
            ("绿", "green", "绿"),
            ("黄色", "yellow", "黄"),
            ("黄", "yellow", "黄"),
            ("橙色", "orange", "橙"),
            ("橙", "orange", "橙"),
            ("青色", "cyan", "青"),
            ("青", "cyan", "青"),
            ("灰色", "gray", "灰"),
            ("灰", "gray", "灰"),
        ]
        color, color_cn = "purple", "紫"
        for kw, eng, cn in color_map:
            if kw in clause:
                color, color_cn = eng, cn
                break

        # Parse kind & shape
        if any(k in clause for k in ("障碍", "箱子", "crate")):
            kind = "obstacle"
            shape = "crate" if mode == "mesh" else "box"
            size_m = 0.05
            shape_cn = "障碍箱"
        elif any(k in clause for k in ("垫子", "区域", "pad")):
            kind = "pad"
            shape = "box"
            size_m = 0.10
            shape_cn = "投放垫"
        elif any(k in clause for k in ("球", "sphere")):
            kind = "graspable"
            mode = "primitive"
            shape = "sphere"
            size_m = 0.019
            shape_cn = "球体"
        elif any(k in clause for k in ("圆柱", "料罐", "canister", "cylinder")):
            kind = "graspable"
            shape = "canister" if mode == "mesh" else "cylinder"
            size_m = 0.018
            shape_cn = "圆柱"
        else:
            kind = "graspable"
            shape = "chamfered_cube" if mode == "mesh" else "box"
            size_m = 0.019
            shape_cn = "方块"

        # Parse (x, y) coordinates
        x_m, y_m = 0.45, 0.20
        m_xy = re.search(r"(-?[0-9]+(?:\.[0-9]+)?)\s*[,，\s]\s*(-?[0-9]+(?:\.[0-9]+)?)", clause)
        if m_xy:
            x_m, y_m = float(m_xy.group(1)), float(m_xy.group(2))

        idx = len(self.controller._require_scene_builder().objects) + 1
        name = f"{color}_{shape}_{idx}"
        label_cn = f"{color_cn}色{shape_cn}"
        return self.controller.add_modeled_object(
            name=name,
            label_cn=label_cn,
            kind=kind,
            modeling_mode=mode,
            shape=shape,
            x_m=x_m,
            y_m=y_m,
            size_m=size_m,
            color=color,
        ).message

    def _execute_clause(self, clause: str) -> Optional[str]:
        # 0. Dynamic MuJoCo modeling clauses (before move/place so '放一个' isn't misparsed)
        modeling_msg = self._try_modeling_clause(clause)
        if modeling_msg is not None:
            return modeling_msg

        # 1. Emergency stop & fault reset
        if any(k in clause for k in ("急停", "紧急停止", "停下", "停止")):
            return self.controller.emergency_stop("对话指令触发急停").message
        if any(k in clause for k in ("复位", "解除故障", "恢复")):
            return self.controller.reset_fault().message

        # 2. Battery level override for testing
        if "设置电量" in clause or "电量设为" in clause:
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)", clause)
            if m:
                return self.controller.set_battery_level(float(m.group(1))).message

        # 3. Energy / status query
        if any(k in clause for k in ("多少电", "电量", "续航", "电压", "状态")):
            st = self.controller.read_state()
            warn = "（低电量警告！）" if st.energy.warning_low_battery else ""
            return (
                f"当前位置 ({st.base.x_m:.2f}, {st.base.y_m:.2f}) m，朝向 {st.base.yaw_deg:.1f}°，"
                f"前方测距 {st.base.front_tof_m:.2f} m；"
                f"3S 电池剩余 {st.energy.soc_pct:.1f}% ({st.energy.voltage_v:.2f} V，"
                f"功耗 {st.energy.power_w:.1f} W，舵机 {st.energy.servo_temp_c:.1f}℃){warn}。"
            )

        # 4. Scene scan
        if any(k in clause for k in ("看看", "扫描", "有什么", "观察")):
            objs = self.controller.scan_scene()
            summary = "；".join(
                f"{o.label_cn}({o.planar_distance_m:.2f}m, {o.bearing_deg:+.0f}°)"
                for o in objs
            )
            return f"桌面扫描结果：{summary}。"

        # 5. Move forward / backward
        if any(k in clause for k in ("前进", "往前", "向前")):
            dist = _parse_distance_m(clause) or 0.30
            return self.controller.move_base(abs(dist)).message
        if any(k in clause for k in ("后退", "往后", "向后", "倒车")):
            dist = _parse_distance_m(clause) or 0.25
            return self.controller.move_base(-abs(dist)).message

        # 6. Turn left / right
        if "左转" in clause:
            ang = _parse_angle_deg(clause) or 90.0
            return self.controller.turn_base(abs(ang)).message
        if "右转" in clause:
            ang = _parse_angle_deg(clause) or 90.0
            return self.controller.turn_base(-abs(ang)).message

        # 7. Pick & Place (handle combined or separate clauses)
        msgs: list[str] = []
        if any(k in clause for k in ("抓", "拿", "夹起")):
            target_obj = "red_cube"
            matched = False
            for alias in ("红色方块", "红方块", "绿色圆柱", "绿圆柱", "黄色方块", "黄方块"):
                if alias in clause:
                    target_obj = alias
                    matched = True
                    break
            if not matched:
                for sc in self.controller.scan_scene():
                    if sc.kind == "graspable" and (sc.name in clause or (sc.label_cn and sc.label_cn in clause)):
                        target_obj = sc.name
                        break
            res = self.controller.pick_object(target_obj)
            msgs.append(res.message)
            if not res.ok:
                return "；".join(msgs)

        if any(k in clause for k in ("放", "递", "送")):
            target_pad = "blue_pad"
            matched_pad = False
            for alias in ("蓝色垫子", "蓝垫子", "原点区域", "原点"):
                if alias in clause:
                    target_pad = alias
                    matched_pad = True
                    break
            if not matched_pad:
                for sc in self.controller.scan_scene():
                    if sc.kind == "pad" and (sc.name in clause or (sc.label_cn and sc.label_cn in clause)):
                        target_pad = sc.name
                        break
            res = self.controller.place_object(target_pad)
            msgs.append(res.message)
            return "；".join(msgs)

        if msgs:
            return "；".join(msgs)

        # 8. Arm presets & gripper
        if any(k in clause for k in ("收臂", "折叠")):
            return self.controller.set_arm_preset("stow").message
        if "归位" in clause or "直立" in clause:
            return self.controller.set_arm_preset("home").message
        if "准备姿态" in clause:
            return self.controller.set_arm_preset("ready").message
        if any(k in clause for k in ("张开夹爪", "打开夹爪", "松开")):
            return self.controller.set_gripper("open").message
        if any(k in clause for k in ("闭合夹爪", "关闭夹爪", "夹紧")):
            return self.controller.set_gripper("close").message

        return None

    def _handle_with_llm(self, text: str) -> str:
        """OpenAI-compatible multi-round tool-calling loop for deepseek / openai / ollama."""
        try:
            base_url, model, api_key = _resolve_provider_config(self.provider, self.model)
            if self.provider in ("deepseek", "openai") and not api_key:
                raise RuntimeError("未配置 API Key")
        except Exception as exc:
            return f"[{self.provider} 调用失败（{exc}），已回退到离线规则模式]\n{self._handle_offline(text)}"

        tools_map: dict[str, Callable[..., Any]] = {
            "read_robot_state": lambda: self.controller.read_state().model_dump(),
            "scan_scene": lambda: {"objects": [o.model_dump() for o in self.controller.scan_scene()]},
            "move_base": lambda distance_m, speed_m_s=0.22: self.controller.move_base(
                float(distance_m), float(speed_m_s)
            ).model_dump(),
            "turn_base": lambda angle_deg: self.controller.turn_base(float(angle_deg)).model_dump(),
            "pick_object": lambda object_name: self.controller.pick_object(str(object_name)).model_dump(),
            "place_object": lambda target_name="blue_pad": self.controller.place_object(
                str(target_name)
            ).model_dump(),
            "set_arm_preset": lambda preset="stow": self.controller.set_arm_preset(str(preset)).model_dump(),
            "set_gripper": lambda action: self.controller.set_gripper(str(action)).model_dump(),
            "set_battery_level": lambda soc_pct: self.controller.set_battery_level(float(soc_pct)).model_dump(),
            "emergency_stop": lambda reason="对话指令触发急停": self.controller.emergency_stop(
                str(reason)
            ).model_dump(),
            "reset_fault": lambda: self.controller.reset_fault().model_dump(),
            "list_modeling_options": lambda: self.controller.list_modeling_options(),
            "add_modeled_object": lambda **kwargs: self.controller.add_modeled_object(**kwargs).model_dump(),
            "remove_modeled_object": lambda name: self.controller.remove_modeled_object(str(name)).model_dump(),
            "apply_scene_template": lambda template_name="default": self.controller.apply_scene_template(
                str(template_name)
            ).model_dump(),
        }

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "你是桌面迷你移动操作机器人（差速小车 + 4轴机械臂 + 3S电池）与 MuJoCo 场景建模的控制中枢。"
                    "请把用户的中文请求准确拆解并依次调用工具执行；"
                    "支持通过 add_modeled_object（可选 mesh 精细网格或 primitive 原语）和 apply_scene_template 动态往 MuJoCo 场景建模；"
                    "如果工具返回 OBSTACLE_STOP、SAFETY_BLOCKED 或 ESTOP，不要盲目重试，直接向用户如实报告安全状态；"
                    "最后只用简洁中文总结实际执行结果与关键状态，不要输出多余客套。"
                ),
            },
            {"role": "user", "content": text},
        ]
        tool_specs = _build_tool_specs()
        executed_summaries: list[str] = []
        max_rounds = 6

        try:
            for _ in range(max_rounds):
                payload = {
                    "model": model,
                    "messages": messages,
                    "tools": tool_specs,
                    "tool_choice": "auto",
                    "temperature": 0.1,
                }
                req = urllib.request.Request(
                    f"{base_url.rstrip('/')}/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))

                msg = data["choices"][0]["message"]
                messages.append(msg)
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    content = (msg.get("content") or "").strip()
                    return content or "已完成。"

                for tc in tool_calls:
                    fn_info = tc.get("function") or {}
                    fn_name = fn_info.get("name", "")
                    fn = tools_map.get(fn_name)
                    if fn is None:
                        result: Any = {"ok": False, "error": f"未知工具: {fn_name}"}
                    else:
                        try:
                            args = json.loads(fn_info.get("arguments") or "{}")
                            if not isinstance(args, dict):
                                raise ValueError("工具参数必须是 JSON 对象")
                            result = fn(**args)
                        except (TypeError, ValueError, json.JSONDecodeError) as exc:
                            result = {"ok": False, "error": f"参数或执行错误: {exc}"}

                    if isinstance(result, dict) and result.get("message"):
                        executed_summaries.append(str(result["message"]))

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", fn_name),
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
        except urllib.error.HTTPError as exc:
            return f"[{self.provider} 调用失败（HTTP {exc.code}），已回退到离线规则模式]\n{self._handle_offline(text)}"
        except Exception as exc:
            return f"[{self.provider} 调用失败（{exc}），已回退到离线规则模式]\n{self._handle_offline(text)}"

        if executed_summaries:
            return "\n".join(f"{i + 1}. {m}" for i, m in enumerate(executed_summaries))
        return "已完成操作。"
