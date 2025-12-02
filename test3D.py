import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  必须导入才能启用3D

from Utils import SlopeSurface3D, spherical_to_cart_on_slope, cart_to_spherical_on_slope


def main():
    # 1. 从 config.ini 读取坡面参数，构造 3D 边坡对象
    slope = SlopeSurface3D.from_config()

    x_toe = slope.x_toe
    H = slope.H
    y_min, y_max = slope.y_range
    pole_x, pole_y, pole_z = slope.pole_coord

    print("=== Slope3D 参数 ===")
    print(f"type        = {slope.slope_type}")
    print(f"x_toe       = {x_toe}")
    print(f"H           = {H}")
    print(f"y_range     = [{y_min}, {y_max}]")
    print(f"pole        = ({pole_x}, {pole_y}, {pole_z})")

    # 2. 选一个直角坐标点，在坡体内部
    #    这里先取 x 在中间、y=0 中线、z 为该处坡面高度的一半
    x_test = x_toe * 0.5
    y_test = 0.0
    z_on_surface = slope.z_surface(x_test, y_test)
    z_test = z_on_surface * 0.5

    # 2.1 直角坐标 -> 极坐标
    r, theta, alpha = cart_to_spherical_on_slope(x_test, y_test, z_test, slope)

    # 2.2 再由极坐标 -> 直角坐标（还原）
    x_rec, y_rec, z_rec = spherical_to_cart_on_slope(r, theta, alpha, slope)

    print("\n=== 坐标转换测试 ===")
    print(f"原始直角坐标: x={x_test:.4f}, y={y_test:.4f}, z={z_test:.4f}")
    print(f"转换到极坐标: r={r:.6f}, theta={theta:.6f}, alpha={alpha:.6f}")
    print(f"再转回直角:   x={x_rec:.4f}, y={y_rec:.4f}, z={z_rec:.4f}")

    # 3. 构造坡面网格
    xs = np.linspace(0.0, x_toe, 80)
    ys = np.linspace(y_min, y_max, 80)
    X, Y = np.meshgrid(xs, ys)
    Z = slope.z_surface(X, Y)  # 对 linear 来说与 y 无关

    # 4. 画3D图
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    # 坡面
    surf = ax.plot_surface(
        X, Y, Z,
        alpha=0.7,
        edgecolor="none",
    )

    # 极点
    ax.scatter(pole_x, pole_y, pole_z, color="red", s=60, label="pole")
    ax.text(pole_x, pole_y, pole_z, "  pole", color="red")

    # 原始点（蓝色）
    ax.scatter(x_test, y_test, z_test, color="blue", s=50, label="original point")

    # 还原点（橙色三角），如果变换无误，应该和蓝点几乎重合
    ax.scatter(x_rec, y_rec, z_rec, color="orange", s=40, marker="^", label="reconstructed")

    # 轴标签
    ax.set_xlabel("x（顺坡方向）")
    ax.set_ylabel("y（坡宽方向）")
    ax.set_zlabel("z（坡高方向）")
    ax.set_title("3D Linear Slope with Coord Transform Test")

    # 让坐标比例差不太离谱（简单版）
    max_range = max(x_toe - 0.0, y_max - y_min, H - 0.0)
    mid_x = 0.5 * (0.0 + x_toe)
    mid_y = 0.5 * (y_min + y_max)
    mid_z = 0.5 * (0.0 + H)
    ax.set_xlim(mid_x - max_range / 2, mid_x + max_range / 2)
    ax.set_ylim(mid_y - max_range / 2, mid_y + max_range / 2)
    ax.set_zlim(mid_z - max_range / 2, mid_z + max_range / 2)

    ax.legend(loc="best")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
