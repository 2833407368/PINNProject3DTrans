import numpy as np
import configparser


# ==========================
# 读取配置
# ==========================

_config = configparser.ConfigParser()
_config.read("config.ini", encoding="utf-8")


class SlopeSurface3D:
    """
    3D 边坡几何类：
    - 负责读取 config.ini 中的坡面设置
    - 计算坡面 z(x,y)
    - 判断点是否在坡体内
    - 提供极点（球坐标原点）位置
    - 后续可以扩展 polyline / spline / DEM
    """

    def __init__(
        self,
        slope_type: str,
        x_toe: float,
        H: float,
        y_min: float,
        y_max: float,
        pole: tuple | None = None,
        extra: dict | None = None,
    ):
        self.slope_type = slope_type
        self.x_toe = float(x_toe)
        self.H = float(H)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.extra = extra or {}

        # 极点：优先使用传入的 pole，否则采用默认策略
        if pole is not None:
            self.pole = tuple(pole)
        else:
            # 默认策略：你约定好的 (x_toe, 0, H)
            self.pole = (self.x_toe, 0.0, self.H)

    # ---------- 工厂方法：从 config.ini 生成实例 ----------

    @classmethod
    def from_config(cls, config: configparser.ConfigParser | None = None) -> "SlopeSurface3D":
        if config is None:
            cfg = _config
        else:
            cfg = config

        s = cfg["SLOPE"]

        slope_type = s.get("type", "linear").lower()

        # 目前只支持 linear，后续在这里分支处理 polyline / dem 等
        if slope_type == "linear":
            # 截面通过 (0, H) 和 (x_toe, 0)
            x_toe = s.getfloat("x_toe")
            H = s.getfloat("H")

            # 原始配置的 y 范围（比如 0 ~ 30）
            y_min_raw = s.getfloat("y_min")
            y_max_raw = s.getfloat("y_max")

            # 按宽度居中到 [-W/2, +W/2]，让 y=0 平分坡体
            width = y_max_raw - y_min_raw
            y_min = -width / 2.0
            y_max = +width / 2.0

            # 极点策略：auto 或手动
            auto_pole = s.getboolean("auto_pole", fallback=True)
            if auto_pole:
                pole = (x_toe, 0.0, H)  # 极点在 y=0 中线
            else:
                pole_x = s.getfloat("pole_x")
                pole_y = s.getfloat("pole_y")
                pole_z = s.getfloat("pole_z")
                pole = (pole_x, pole_y, pole_z)

            return cls(
                slope_type="linear",
                x_toe=x_toe,
                H=H,
                y_min=y_min,
                y_max=y_max,
                pole=pole,
            )

        else:
            # 预留：以后扩展 polyline / spline / dem
            raise NotImplementedError(f"Slope type '{slope_type}' is not implemented yet.")

    # ---------- 坡面函数 ----------

    def z_of_x(self, x):
        """
        返回给定 x 处坡面的 z 值（与 y 无关）。
        当前仅实现 linear:
            通过 (0,H) 和 (x_toe,0)
            z(x) = H * (1 - x/x_toe)
        """
        x = np.asarray(x)
        if self.slope_type == "linear":
            return self.H * (1.0 - x / self.x_toe)
        else:
            raise NotImplementedError(f"z_of_x not implemented for type '{self.slope_type}'")

    def z_surface(self, x, y):
        """
        3D 坡面 z(x,y)。
        对 linear 情况，与 y 无关。
        未来 polyline / spline / dem 可以在这里做更复杂逻辑。
        """
        # x, y 形状会按 numpy 广播
        return self.z_of_x(x)

    # ---------- 坡体内部判定 ----------

    def inside(self, x, y, z, eps: float = 1e-8):
        """
        判断点 (x,y,z) 是否在坡体内（或坡面/底面/侧面上）。
        当前简化为：

            0 <= x <= x_toe
            y_min <= y <= y_max
            0 <= z <= z_surface(x)

        x, y, z 可为标量或 ndarray，返回布尔 ndarray。
        """
        x = np.asarray(x)
        y = np.asarray(y)
        z = np.asarray(z)

        z_s = self.z_surface(x, y)

        cond_x = (x >= -eps) & (x <= self.x_toe + eps)
        cond_y = (y >= self.y_min - eps) & (y <= self.y_max + eps)
        cond_z = (z >= -eps) & (z <= z_s + eps)

        return cond_x & cond_y & cond_z

    # ---------- 一些辅助属性 ----------

    @property
    def slope_length(self) -> float:
        """顺坡方向水平长度，目前等于 x_toe。"""
        return self.x_toe

    @property
    def slope_height(self) -> float:
        """最大坡高，目前等于 H。"""
        return self.H

    @property
    def y_range(self) -> tuple[float, float]:
        """y 方向坡体范围。"""
        return (self.y_min, self.y_max)

    @property
    def pole_coord(self) -> tuple[float, float, float]:
        """极点坐标（球坐标原点）。"""
        return self.pole

##############################
def spherical_to_cart_3d(r, theta, alpha, x0, y0, z0, R=None):
    """
    通用 3D 球坐标 -> 直角坐标（使用 α 作为仰角）。
    """
    r_cos_alpha = r * np.cos(alpha)
    lx = r_cos_alpha * np.cos(theta)
    ly = r_cos_alpha * np.sin(theta)
    lz = r * np.sin(alpha)

    v_local = np.stack([lx, ly, lz], axis=0)

    if R is not None:
        v_global = R @ v_local
        gx, gy, gz = v_global[0], v_global[1], v_global[2]
    else:
        gx, gy, gz = lx, ly, lz

    x = x0 + gx
    y = y0 + gy
    z = z0 + gz
    return x, y, z


def spherical_to_cart_on_slope(r, theta, alpha, slope: SlopeSurface3D):
    """
    使用某个 SlopeSurface3D 实例的极点，将 (r,theta,alpha) 转到全局 (x,y,z)。
    """
    x0, y0, z0 = slope.pole_coord
    return spherical_to_cart_3d(r, theta, alpha, x0, y0, z0, R=None)

def cart_to_spherical_3d(x, y, z, x0, y0, z0, R=None):
    """
    全局直角坐标 (x, y, z) -> 三维球坐标 (r, theta, alpha)

    定义与 spherical_to_cart_3d 保持一致：
        theta: 水平角（相对 x 轴，绕 z 轴）
        alpha: 仰角（相对水平面，向上为正）
    """
    dx = x - x0
    dy = y - y0
    dz = z - z0

    if R is not None:
        v_global = np.stack([dx, dy, dz], axis=0)
        v_local = R.T @ v_global
        lx, ly, lz = v_local[0], v_local[1], v_local[2]
    else:
        lx, ly, lz = dx, dy, dz

    r = np.sqrt(lx ** 2 + ly ** 2 + lz ** 2)
    rho = np.sqrt(lx ** 2 + ly ** 2)  # 水平投影长度

    theta = np.arctan2(ly, lx)
    alpha = np.arctan2(lz, rho)

    return r, theta, alpha


def cart_to_spherical_on_slope(x, y, z, slope: SlopeSurface3D):
    """
    使用某个 SlopeSurface3D 实例的极点，将全局 (x,y,z) 转为 (r,theta,alpha)。
    """
    x0, y0, z0 = slope.pole_coord
    return cart_to_spherical_3d(x, y, z, x0, y0, z0, R=None)

