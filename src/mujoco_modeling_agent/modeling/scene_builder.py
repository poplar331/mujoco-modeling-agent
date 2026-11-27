"""Dynamic MJCF scene builder supporting primitive, STL mesh, and template modeling."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

ModelingMode = Literal["primitive", "mesh"]
ObjectKind = Literal["graspable", "obstacle", "pad"]

COLOR_RGBA: dict[str, str] = {
    "red": "0.84 0.20 0.20 1",
    "红": "0.84 0.20 0.20 1",
    "红色": "0.84 0.20 0.20 1",
    "blue": "0.18 0.48 0.88 1",
    "蓝": "0.18 0.48 0.88 1",
    "蓝色": "0.18 0.48 0.88 1",
    "green": "0.18 0.66 0.34 1",
    "绿": "0.18 0.66 0.34 1",
    "绿色": "0.18 0.66 0.34 1",
    "yellow": "0.92 0.74 0.16 1",
    "黄": "0.92 0.74 0.16 1",
    "黄色": "0.92 0.74 0.16 1",
    "purple": "0.58 0.30 0.82 1",
    "紫": "0.58 0.30 0.82 1",
    "紫色": "0.58 0.30 0.82 1",
    "orange": "0.92 0.46 0.14 1",
    "橙": "0.92 0.46 0.14 1",
    "橙色": "0.92 0.46 0.14 1",
    "cyan": "0.12 0.74 0.82 1",
    "青": "0.12 0.74 0.82 1",
    "青色": "0.12 0.74 0.82 1",
    "gray": "0.42 0.46 0.52 1",
    "灰": "0.42 0.46 0.52 1",
    "灰色": "0.42 0.46 0.52 1",
}

MODELING_OPTIONS: dict[str, object] = {
    "modeling_modes": [
        {
            "id": "mesh",
            "label": "精细 STL 网格 (mesh)",
            "description": "使用预制倒角方块、工业料罐或带框障碍箱网格，透明碰撞体 + 高精视觉层。",
            "shapes": ["chamfered_cube", "canister", "crate"],
        },
        {
            "id": "primitive",
            "label": "MJCF 基础原语 (primitive)",
            "description": "使用 MuJoCo 原生 box / cylinder / sphere / capsule 参数化实时生成。",
            "shapes": ["box", "cylinder", "sphere", "capsule"],
        },
    ],
    "kinds": ["graspable", "obstacle", "pad"],
    "colors": ["red", "blue", "green", "yellow", "purple", "orange", "cyan", "gray"],
    "templates": [
        {"id": "default", "label": "标准桌面 (default)"},
        {"id": "sorting_station", "label": "多工件分拣工位 (sorting_station)"},
        {"id": "obstacle_course", "label": "避障测试通道 (obstacle_course)"},
    ],
}

_SAFE_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,47}$")


def resolve_rgba(color: str, alpha_override: Optional[float] = None) -> str:
    c = color.strip().lower()
    if c in COLOR_RGBA:
        rgba = COLOR_RGBA[c]
    elif len(c.split()) in (3, 4):
        parts = c.split()
        rgba = " ".join(parts[:4]) if len(parts) == 4 else f"{parts[0]} {parts[1]} {parts[2]} 1"
    else:
        rgba = COLOR_RGBA["purple"]

    if alpha_override is not None:
        parts = rgba.split()
        return f"{parts[0]} {parts[1]} {parts[2]} {alpha_override:.2f}"
    return rgba


class ModeledObject(BaseModel):
    name: str
    label_cn: str = ""
    kind: ObjectKind = "graspable"
    modeling_mode: ModelingMode = "mesh"
    shape: str = "chamfered_cube"
    x_m: float = 0.45
    y_m: float = 0.20
    size_m: float = Field(default=0.019, ge=0.012, le=0.12)
    color: str = "purple"
    mass_kg: float = Field(default=0.04, ge=0.005, le=2.0)


class MuJoCoSceneBuilder:
    """Builds dynamic MJCF XML on top of base mini_mobile_arm.xml."""

    def __init__(self, base_xml_path: Path) -> None:
        self.base_xml_path = Path(base_xml_path)
        self.active_xml_path = self.base_xml_path.parent / "_active_scene.xml"
        self.objects: dict[str, ModeledObject] = {}
        self.active_template: str = "default"
        self._base_reserved = {
            "red_cube",
            "green_cylinder",
            "yellow_cube",
            "blue_pad",
            "home_pad",
            "obstacle_box",
            "base_link",
            "floor",
        }

    def _validate_object(self, obj: ModeledObject) -> None:
        if not _SAFE_NAME_RE.match(obj.name):
            raise ValueError(
                f"物体名称 '{obj.name}' 必须以英文字母开头，仅含字母/数字/下划线且不超过48字符。"
            )
        if obj.name in self._base_reserved:
            raise ValueError(f"名称 '{obj.name}' 为基础场景保留名称，请换一个名称。")
        if abs(obj.x_m) > 1.0 or abs(obj.y_m) > 1.0:
            raise ValueError(f"坐标 ({obj.x_m:.2f}, {obj.y_m:.2f}) 超出桌面安全范围 [-1.0, 1.0] m。")
        if math.hypot(obj.x_m, obj.y_m) < 0.22:
            raise ValueError(
                f"坐标 ({obj.x_m:.2f}, {obj.y_m:.2f}) 距原点过近（< 0.22 m），会与出生机器车体干涉。"
            )

    def add_object(self, obj: ModeledObject) -> ModeledObject:
        self._validate_object(obj)
        if not obj.label_cn.strip():
            obj = obj.model_copy(update={"label_cn": obj.name})
        self.objects[obj.name] = obj
        return obj

    def remove_object(self, name: str) -> bool:
        target = name.strip()
        if target in self.objects:
            del self.objects[target]
            return True
        for k, v in list(self.objects.items()):
            if v.label_cn == target:
                del self.objects[k]
                return True
        return False

    def clear_objects(self) -> None:
        self.objects.clear()
        self.active_template = "default"

    def apply_template(self, template_name: str) -> list[ModeledObject]:
        tpl = template_name.strip().lower()
        self.clear_objects()
        if tpl == "default":
            self.active_template = "default"
            return []
        if tpl == "sorting_station":
            self.active_template = "sorting_station"
            presets = [
                ModeledObject(
                    name="purple_cube",
                    label_cn="紫色方块",
                    kind="graspable",
                    modeling_mode="mesh",
                    shape="chamfered_cube",
                    x_m=0.44,
                    y_m=0.18,
                    size_m=0.019,
                    color="purple",
                ),
                ModeledObject(
                    name="cyan_canister",
                    label_cn="青色料罐",
                    kind="graspable",
                    modeling_mode="mesh",
                    shape="canister",
                    x_m=0.46,
                    y_m=-0.18,
                    size_m=0.018,
                    color="cyan",
                ),
                ModeledObject(
                    name="orange_ball",
                    label_cn="橙色测试球",
                    kind="graspable",
                    modeling_mode="primitive",
                    shape="sphere",
                    x_m=0.34,
                    y_m=0.22,
                    size_m=0.019,
                    color="orange",
                ),
                ModeledObject(
                    name="green_pad",
                    label_cn="绿色分拣区",
                    kind="pad",
                    modeling_mode="primitive",
                    shape="box",
                    x_m=-0.22,
                    y_m=0.42,
                    size_m=0.10,
                    color="green",
                ),
            ]
            for item in presets:
                self.add_object(item)
            return presets
        if tpl == "obstacle_course":
            self.active_template = "obstacle_course"
            presets = [
                ModeledObject(
                    name="crate_left",
                    label_cn="左侧障碍箱",
                    kind="obstacle",
                    modeling_mode="mesh",
                    shape="crate",
                    x_m=0.58,
                    y_m=0.24,
                    size_m=0.05,
                    color="gray",
                ),
                ModeledObject(
                    name="crate_right",
                    label_cn="右侧障碍箱",
                    kind="obstacle",
                    modeling_mode="primitive",
                    shape="box",
                    x_m=0.52,
                    y_m=-0.24,
                    size_m=0.05,
                    color="orange",
                ),
                ModeledObject(
                    name="purple_target",
                    label_cn="紫色目标块",
                    kind="graspable",
                    modeling_mode="mesh",
                    shape="chamfered_cube",
                    x_m=0.72,
                    y_m=0.0,
                    size_m=0.019,
                    color="purple",
                ),
            ]
            for item in presets:
                self.add_object(item)
            return presets
        raise ValueError(
            f"未知场景模板 '{template_name}'，可选: default, sorting_station, obstacle_course"
        )

    def _render_object_xml(self, obj: ModeledObject) -> str:
        rgba = resolve_rgba(obj.color)
        if obj.kind == "pad":
            pad_rgba = resolve_rgba(obj.color, alpha_override=0.80)
            return (
                f'    <geom name="{obj.name}" type="box" pos="{obj.x_m:.4f} {obj.y_m:.4f} 0.0015" '
                f'size="{obj.size_m:.4f} {obj.size_m:.4f} 0.0015" rgba="{pad_rgba}" '
                f'contype="0" conaffinity="0"/>'
            )

        if obj.kind == "obstacle":
            if obj.modeling_mode == "mesh":
                return (
                    f'    <geom name="{obj.name}" type="box" pos="{obj.x_m:.4f} {obj.y_m:.4f} 0.0700" '
                    f'size="0.0500 0.1000 0.0700" rgba="0 0 0 0"/>\n'
                    f'    <geom name="{obj.name}_vis" type="mesh" mesh="obstacle_crate_mesh" '
                    f'pos="{obj.x_m:.4f} {obj.y_m:.4f} 0.0700" rgba="{rgba}" '
                    f'contype="0" conaffinity="0"/>'
                )
            hz = max(0.065, obj.size_m * 1.4)
            return (
                f'    <geom name="{obj.name}" type="box" pos="{obj.x_m:.4f} {obj.y_m:.4f} {hz:.4f}" '
                f'size="{obj.size_m:.4f} {obj.size_m * 1.6:.4f} {hz:.4f}" rgba="{rgba}"/>'
            )

        # graspable dynamic body
        shape = obj.shape.strip().lower()
        if obj.modeling_mode == "mesh":
            if shape in ("canister", "cylinder"):
                z0 = 0.022
                return (
                    f'    <body name="{obj.name}" pos="{obj.x_m:.4f} {obj.y_m:.4f} {z0:.4f}">\n'
                    f'      <freejoint name="{obj.name}_joint"/>\n'
                    f'      <geom name="{obj.name}_geom" type="cylinder" size="0.018 0.022" '
                    f'mass="{obj.mass_kg:.4f}" rgba="0 0 0 0" class="grasp_object"/>\n'
                    f'      <geom name="{obj.name}_vis" type="mesh" mesh="cylinder_canister_mesh" '
                    f'rgba="{rgba}" contype="0" conaffinity="0" mass="0"/>\n'
                    f'    </body>'
                )
            z0 = 0.019
            return (
                f'    <body name="{obj.name}" pos="{obj.x_m:.4f} {obj.y_m:.4f} {z0:.4f}">\n'
                f'      <freejoint name="{obj.name}_joint"/>\n'
                f'      <geom name="{obj.name}_geom" type="box" size="0.019 0.019 0.019" '
                f'mass="{obj.mass_kg:.4f}" rgba="0 0 0 0" class="grasp_object"/>\n'
                f'      <geom name="{obj.name}_vis" type="mesh" mesh="cube_chamfered_mesh" '
                f'rgba="{rgba}" contype="0" conaffinity="0" mass="0"/>\n'
                f'    </body>'
            )

        # primitive graspable
        s = min(obj.size_m, 0.028)
        if shape == "cylinder":
            z0 = s * 1.15
            geom_tag = f'type="cylinder" size="{s:.4f} {z0:.4f}"'
        elif shape == "sphere":
            z0 = s
            geom_tag = f'type="sphere" size="{s:.4f}"'
        elif shape == "capsule":
            z0 = s * 1.4
            geom_tag = f'type="capsule" size="{s * 0.75:.4f} {s * 0.65:.4f}"'
        else:
            z0 = s
            geom_tag = f'type="box" size="{s:.4f} {s:.4f} {s:.4f}"'

        return (
            f'    <body name="{obj.name}" pos="{obj.x_m:.4f} {obj.y_m:.4f} {z0:.4f}">\n'
            f'      <freejoint name="{obj.name}_joint"/>\n'
            f'      <geom name="{obj.name}_geom" {geom_tag} '
            f'mass="{obj.mass_kg:.4f}" rgba="{rgba}" class="grasp_object"/>\n'
            f'    </body>'
        )

    def build_xml(self) -> str:
        base_xml = self.base_xml_path.read_text(encoding="utf-8")
        if not self.objects:
            return base_xml
        snippets = "\n".join(self._render_object_xml(obj) for obj in self.objects.values())
        marker = "  </worldbody>"
        if marker not in base_xml:
            raise ValueError("Base MJCF missing </worldbody> marker.")
        injection = f"\n    <!-- Dynamic modeled objects ({self.active_template}) -->\n{snippets}\n{marker}"
        return base_xml.replace(marker, injection, 1)

    def write_active_xml(self) -> Path:
        xml_text = self.build_xml()
        self.active_xml_path.write_text(xml_text, encoding="utf-8")
        return self.active_xml_path

    def get_dynamic_catalog(self) -> list[tuple[str, str, str]]:
        return [(o.name, o.label_cn or o.name, o.kind) for o in self.objects.values()]
