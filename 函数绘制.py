import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sympy import symbols, lambdify, parse_expr, sin, cos, exp
from sympy.parsing.sympy_parser import standard_transformations, implicit_multiplication_application
import plotly.graph_objects as go
from scipy.optimize import fsolve

# ---------------------- 页面样式（中医药背景） ----------------------
# 注：PyCharm会提示CSS属性"未解析"，但不影响运行
st.markdown("""
<style>
/* 全局背景（你的图片链接） */
.stApp {
    background-image: url("https://i.ibb.co/d0bnGXhX/shuimo.webp");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    font-family: "KaiTi", "SimSun", serif;
}
/* 内容容器半透明 */
.tab-content {
    background-color: rgba(255, 253, 245, 0.9);
    border-radius: 10px;
    padding: 20px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.2);
    margin-bottom: 20px;
}
/* 标题样式 */
.section-title {
    color: #8B4513;
    border-bottom: 2px solid #8B4513;
    padding-bottom: 5px;
    margin-bottom: 15px;
}
/* 按钮样式 */
.stButton > button {
    background-color: #F5DEB3;
    color: #8B4513;
    border: 1px solid #8B4513;
}
.stButton > button:hover {
    background-color: #DEB887;
}
/* 交点表格 */
.intersection-table {
    margin-top: 10px;
    border-collapse: collapse;
    width: 100%;
}
.intersection-table th, .intersection-table td {
    border: 1px solid #8B4513;
    padding: 8px;
    text-align: center;
    background-color: rgba(255, 250, 240, 0.95);
}
.intersection-table th {
    background-color: #F5DEB3;
}
</style>
""", unsafe_allow_html=True)

# ---------------------- 初始化Session State ----------------------
if "2d_funcs" not in st.session_state:
    st.session_state["2d_funcs"] = [
        {"expr": "sin(x)", "color": "#2c3e50", "a": 1.0, "b": 0.0}
    ]
if "3d_surfs" not in st.session_state:
    st.session_state["3d_surfs"] = [
        {"expr": "X**2 + Y**2", "range": (-3.0, 3.0), "color": "viridis"}
    ]
if "3d_curve" not in st.session_state:
    st.session_state["3d_curve"] = {
        "x_expr": "t", "y_expr": "t", "z_expr": "t",
        "t_range": (-2.0, 2.0), "color": "#ff0000"
    }
if "intersections" not in st.session_state:
    st.session_state["intersections"] = {"2d": [], "3d_curve_surf": [], "3d_surf_surf": []}

st.title("📊 岐黄数理")

# ---------------------- 选项卡切换 ----------------------
tab2d, tab3d = st.tabs(["二维函数可视化", "三维曲面与曲线可视化"])

# ---------------------- 二维可视化功能 ----------------------
with tab2d:
    st.markdown('<div class="tab-content">', unsafe_allow_html=True)

    # 1. 函数管理
    st.markdown('<h3 class="section-title">二维函数配置</h3>', unsafe_allow_html=True)
    col_add, col_del = st.columns(2)
    with col_add:
        if st.button("添加新函数"):
            new_idx = len(st.session_state["2d_funcs"]) + 1
            st.session_state["2d_funcs"].append({
                "expr": f"x**{new_idx}",
                "color": f"#{np.random.randint(0, 255):02x}{np.random.randint(0, 255):02x}{np.random.randint(0, 255):02x}",
                "a": 1.0, "b": 0.0
            })
    with col_del:
        if st.button("删除最后一个函数") and len(st.session_state["2d_funcs"]) > 1:
            st.session_state["2d_funcs"].pop()

    # 2. 函数参数配置
    for i, func in enumerate(st.session_state["2d_funcs"]):
        with st.expander(f"函数 {i + 1}", expanded=True):
            func["expr"] = st.text_input(
                f"函数表达式 (y=)", func["expr"], key=f"2d_expr_{i}"
            )
            func["color"] = st.color_picker("曲线颜色", func["color"], key=f"2d_color_{i}")

            # 参数调节（平移、伸缩）
            col1, col2 = st.columns(2)
            with col1:
                func["a"] = st.slider("伸缩系数 (a)", 0.1, 3.0, func["a"], 0.1, key=f"2d_a_{i}")
            with col2:
                func["b"] = st.slider("平移量 (b)", -5.0, 5.0, func["b"], 0.5, key=f"2d_b_{i}")

    # 3. 典型函数示例
    st.markdown('<h3 class="section-title">典型函数示例</h3>', unsafe_allow_html=True)
    example_2d = {
        "一次函数": "2*x + 3",
        "二次函数": "x**2 - 2*x",
        "正弦函数": "sin(x)",
        "余弦函数": "cos(x)",
        "指数函数": "exp(x/2)"
    }
    selected_example = st.selectbox("选择示例函数", list(example_2d.keys()))
    if st.button("加载示例到当前函数"):
        st.session_state["2d_funcs"][0]["expr"] = example_2d[selected_example]

    # 4. 绘图范围
    st.markdown('<h3 class="section-title">绘图范围</h3>', unsafe_allow_html=True)
    x_range = st.slider("X轴范围", -10.0, 10.0, (-2 * np.pi, 2 * np.pi), key="2d_x_range")
    y_range = st.slider("Y轴范围", -5.0, 5.0, (-2.0, 2.0), key="2d_y_range")

    # 5. 计算曲线交点（显示坐标）
    st.markdown('<h3 class="section-title">曲线关系展示</h3>', unsafe_allow_html=True)
    if st.button("计算曲线交点") and len(st.session_state["2d_funcs"]) >= 2:
        x = symbols('x')
        funcs = []
        valid = True
        for func in st.session_state["2d_funcs"]:
            try:
                expr = parse_expr(func["expr"],
                                  transformations=standard_transformations + (implicit_multiplication_application,))
                f = lambdify(x, func["a"] * expr + func["b"], 'numpy')
                funcs.append(f)
            except:
                st.warning(f"函数 {i + 1} 解析失败，无法计算交点")
                valid = False
        if valid:
            intersections = []


            def diff_func(x_val):
                return funcs[0](x_val) - funcs[1](x_val)


            x_samples = np.linspace(x_range[0], x_range[1], 200)
            diff_samples = diff_func(x_samples)
            sign_changes = np.where(np.diff(np.sign(diff_samples)))[0]

            for idx in sign_changes:
                x0 = x_samples[idx]
                x_root = fsolve(diff_func, x0)[0]
                if x_range[0] < x_root < x_range[1]:
                    y_root = funcs[0](x_root)
                    intersections.append((round(x_root, 4), round(y_root, 4)))

        intersections = list(set(intersections))
        st.session_state["intersections"]["2d"] = intersections
        if intersections:
            st.success(f"找到 {len(intersections)} 个交点：")
            st.markdown("""
            <table class="intersection-table">
                <tr>
                    <th>交点序号</th>
                    <th>X坐标</th>
                    <th>Y坐标</th>
                </tr>
            """, unsafe_allow_html=True)
            for i, (x_val, y_val) in enumerate(intersections):
                st.markdown(f"""
                <tr>
                    <td>{i + 1}</td>
                    <td>{x_val}</td>
                    <td>{y_val}</td>
                </tr>
                """, unsafe_allow_html=True)
            st.markdown("</table>", unsafe_allow_html=True)
        else:
            st.info("未找到交点或交点超出范围")

    # 6. 绘制图像
    st.markdown('<h3 class="section-title">函数图像</h3>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.linspace(x_range[0], x_range[1], 1000)

    for i, func in enumerate(st.session_state["2d_funcs"]):
        try:
            sym_x = symbols('x')
            sym_expr = parse_expr(func["expr"],
                                  transformations=standard_transformations + (implicit_multiplication_application,))
            f = lambdify(sym_x, func["a"] * sym_expr + func["b"], 'numpy')
            y = f(x)
            ax.plot(x, y, color=func["color"], label=f"函数 {i + 1}")
        except Exception as e:
            st.warning(f"函数 {i + 1} 绘制失败：{str(e)}")

    if st.session_state["intersections"]["2d"]:
        inter_x = [p[0] for p in st.session_state["intersections"]["2d"]]
        inter_y = [p[1] for p in st.session_state["intersections"]["2d"]]
        ax.scatter(inter_x, inter_y, color="red", s=80, marker="*", label="交点")

    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------- 三维可视化功能 ----------------------
with tab3d:
    st.markdown('<div class="tab-content">', unsafe_allow_html=True)

    # 1. 曲面配置
    st.markdown('<h3 class="section-title">三维曲面配置</h3>', unsafe_allow_html=True)
    col_add_surf, col_del_surf = st.columns(2)
    with col_add_surf:
        if st.button("添加新曲面") and len(st.session_state["3d_surfs"]) < 2:
            new_idx = len(st.session_state["3d_surfs"]) + 1
            st.session_state["3d_surfs"].append({
                "expr": f"X**2 - {new_idx}*Y**2", "range": (-3.0, 3.0),
                "color": "plasma" if new_idx == 2 else "viridis"
            })
    with col_del_surf:
        if st.button("删除最后一个曲面") and len(st.session_state["3d_surfs"]) > 1:
            st.session_state["3d_surfs"].pop()

    for i, surf in enumerate(st.session_state["3d_surfs"]):
        with st.expander(f"曲面 {i + 1}", expanded=True):
            surf["expr"] = st.text_input(
                f"曲面表达式 (Z=)", surf["expr"], key=f"3d_surf_expr_{i}"
            )
            surf["range"] = st.slider(
                f"曲面X/Y范围", -5.0, 5.0,
                tuple(map(float, surf["range"])),
                key=f"3d_surf_range_{i}"
            )
            surf["color"] = st.selectbox(
                f"曲面颜色映射", ["viridis", "plasma", "inferno", "magma"],
                index=["viridis", "plasma", "inferno", "magma"].index(surf["color"]),
                key=f"3d_surf_cmap_{i}"
            )

    # 2. 三维曲线配置
    st.markdown('<h3 class="section-title">三维曲线配置</h3>', unsafe_allow_html=True)
    with st.expander("曲线参数（参数方程）", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.session_state["3d_curve"]["x_expr"] = st.text_input(
                "x(t)表达式", st.session_state["3d_curve"]["x_expr"], key="3d_curve_x"
            )
        with col2:
            st.session_state["3d_curve"]["y_expr"] = st.text_input(
                "y(t)表达式", st.session_state["3d_curve"]["y_expr"], key="3d_curve_y"
            )
        with col3:
            st.session_state["3d_curve"]["z_expr"] = st.text_input(
                "z(t)表达式", st.session_state["3d_curve"]["z_expr"], key="3d_curve_z"
            )
        st.session_state["3d_curve"]["t_range"] = st.slider(
            "参数t范围", -5.0, 5.0, st.session_state["3d_curve"]["t_range"], key="3d_curve_t_range"
        )
        st.session_state["3d_curve"]["color"] = st.color_picker(
            "曲线颜色", st.session_state["3d_curve"]["color"], key="3d_curve_color"
        )

    # 3. 典型示例
    st.markdown('<h3 class="section-title">典型曲面/曲线示例</h3>', unsafe_allow_html=True)
    example_3d_surf = {
        "抛物面": "X**2 + Y**2",
        "马鞍面": "X**2 - Y**2",
        "球面": "sqrt(4 - X**2 - Y**2)",
        "锥面": "sqrt(X**2 + Y**2)"
    }
    example_3d_curve = {
        "直线": {"x": "t", "y": "t", "z": "t"},
        "螺旋线": {"x": "sin(t)", "y": "cos(t)", "z": "t/3"},
        "抛物线": {"x": "t", "y": "0", "z": "t**2"}
    }
    col_surf_ex, col_curve_ex = st.columns(2)
    with col_surf_ex:
        selected_surf_ex = st.selectbox("选择曲面示例", list(example_3d_surf.keys()))
        if st.button("加载曲面示例"):
            st.session_state["3d_surfs"][0]["expr"] = example_3d_surf[selected_surf_ex]
    with col_curve_ex:
        selected_curve_ex = st.selectbox("选择曲线示例", list(example_3d_curve.keys()))
        if st.button("加载曲线示例"):
            st.session_state["3d_curve"]["x_expr"] = example_3d_curve[selected_curve_ex]["x"]
            st.session_state["3d_curve"]["y_expr"] = example_3d_curve[selected_curve_ex]["y"]
            st.session_state["3d_curve"]["z_expr"] = example_3d_curve[selected_curve_ex]["z"]

    # 4. 计算关系（显示3D交点坐标）
    st.markdown('<h3 class="section-title">三维关系展示</h3>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("计算曲线-曲面交点"):
            try:
                X, Y, Z, t = symbols('X Y Z t')
                surf_expr = parse_expr(
                    st.session_state["3d_surfs"][0]["expr"],
                    transformations=standard_transformations + (implicit_multiplication_application,),
                    local_dict={"X": X, "Y": Y}
                )
                f_surf = lambdify((X, Y), surf_expr, 'numpy')

                curve_x = lambdify(t, parse_expr(st.session_state["3d_curve"]["x_expr"], local_dict={"t": t}), 'numpy')
                curve_y = lambdify(t, parse_expr(st.session_state["3d_curve"]["y_expr"], local_dict={"t": t}), 'numpy')
                curve_z = lambdify(t, parse_expr(st.session_state["3d_curve"]["z_expr"], local_dict={"t": t}), 'numpy')


                def diff_func(t_val):
                    x_t = curve_x(t_val)
                    y_t = curve_y(t_val)
                    return curve_z(t_val) - f_surf(x_t, y_t)


                t_samples = np.linspace(st.session_state["3d_curve"]["t_range"][0],
                                        st.session_state["3d_curve"]["t_range"][1], 200)
                diff_samples = diff_func(t_samples)
                sign_changes = np.where(np.diff(np.sign(diff_samples)))[0]

                intersections = []
                for idx in sign_changes:
                    t0 = t_samples[idx]
                    t_root = fsolve(diff_func, t0)[0]
                    if st.session_state["3d_curve"]["t_range"][0] < t_root < st.session_state["3d_curve"]["t_range"][1]:
                        x_root = curve_x(t_root)
                        y_root = curve_y(t_root)
                        z_root = curve_z(t_root)
                        intersections.append((round(x_root, 4), round(y_root, 4), round(z_root, 4)))

                st.session_state["intersections"]["3d_curve_surf"] = intersections
                if intersections:
                    st.success(f"找到 {len(intersections)} 个曲线-曲面交点：")
                    st.markdown("""
                    <table class="intersection-table">
                        <tr>
                            <th>交点序号</th>
                            <th>X坐标</th>
                            <th>Y坐标</th>
                            <th>Z坐标</th>
                        </tr>
                    """, unsafe_allow_html=True)
                    for i, (x_val, y_val, z_val) in enumerate(intersections):
                        st.markdown(f"""
                        <tr>
                            <td>{i + 1}</td>
                            <td>{x_val}</td>
                            <td>{y_val}</td>
                            <td>{z_val}</td>
                        </tr>
                        """, unsafe_allow_html=True)
                    st.markdown("</table>", unsafe_allow_html=True)
                else:
                    st.info("未找到交点或交点超出范围")
            except Exception as e:
                st.error(f"计算失败：{str(e)}")
    with col2:
        if st.button("计算曲面-曲面交线（示意）") and len(st.session_state["3d_surfs"]) >= 2:
            st.session_state["intersections"]["3d_surf_surf"] = "ready"
            st.info("已生成曲面交线示意（红色曲线）")

    # 5. 绘制3D图像
    st.markdown('<h3 class="section-title">三维可视化</h3>', unsafe_allow_html=True)
    fig = go.Figure()
    X_sym, Y_sym = symbols('X Y')

    for i, surf in enumerate(st.session_state["3d_surfs"]):
        try:
            surf_expr = parse_expr(
                surf["expr"],
                transformations=standard_transformations + (implicit_multiplication_application,),
                local_dict={"X": X_sym, "Y": Y_sym}
            )
            f_surf = lambdify((X_sym, Y_sym), surf_expr, 'numpy')
            x = np.linspace(surf["range"][0], surf["range"][1], 50)
            y = np.linspace(surf["range"][0], surf["range"][1], 50)
            X_grid, Y_grid = np.meshgrid(x, y)
            Z_grid = f_surf(X_grid, Y_grid)

            fig.add_trace(go.Surface(
                x=X_grid, y=Y_grid, z=Z_grid,
                colorscale=surf["color"],
                opacity=0.7,
                name=f"曲面 {i + 1}"
            ))
        except Exception as e:
            st.warning(f"曲面 {i + 1} 绘制失败：{str(e)}")

    try:
        t_sym = symbols('t')
        curve_x = lambdify(t_sym, parse_expr(st.session_state["3d_curve"]["x_expr"], local_dict={"t": t_sym}), 'numpy')
        curve_y = lambdify(t_sym, parse_expr(st.session_state["3d_curve"]["y_expr"], local_dict={"t": t_sym}), 'numpy')
        curve_z = lambdify(t_sym, parse_expr(st.session_state["3d_curve"]["z_expr"], local_dict={"t": t_sym}), 'numpy')
        t_vals = np.linspace(
            st.session_state["3d_curve"]["t_range"][0],
            st.session_state["3d_curve"]["t_range"][1],
            200
        )
        x_curve = curve_x(t_vals)
        y_curve = curve_y(t_vals)
        z_curve = curve_z(t_vals)

        fig.add_trace(go.Scatter3d(
            x=x_curve, y=y_curve, z=z_curve,
            mode='lines',
            line=dict(color=st.session_state["3d_curve"]["color"], width=3),
            name="3D曲线"
        ))
    except Exception as e:
        st.warning(f"曲线绘制失败：{str(e)}")

    if st.session_state["intersections"]["3d_curve_surf"]:
        inter_x = [p[0] for p in st.session_state["intersections"]["3d_curve_surf"]]
        inter_y = [p[1] for p in st.session_state["intersections"]["3d_curve_surf"]]
        inter_z = [p[2] for p in st.session_state["intersections"]["3d_curve_surf"]]
        fig.add_trace(go.Scatter3d(
            x=inter_x, y=inter_y, z=inter_z,
            mode='markers',
            marker=dict(color="gold", size=8, symbol="star"),
            name="曲线-曲面交点"
        ))

    if st.session_state["intersections"]["3d_surf_surf"] == "ready" and len(st.session_state["3d_surfs"]) >= 2:
        try:
            surf1_expr = parse_expr(st.session_state["3d_surfs"][0]["expr"], local_dict={"X": X_sym, "Y": Y_sym})
            surf2_expr = parse_expr(st.session_state["3d_surfs"][1]["expr"], local_dict={"X": X_sym, "Y": Y_sym})
            f1 = lambdify((X_sym, Y_sym), surf1_expr, 'numpy')
            f2 = lambdify((X_sym, Y_sym), surf2_expr, 'numpy')
            x = np.linspace(st.session_state["3d_surfs"][0]["range"][0], st.session_state["3d_surfs"][0]["range"][1],
                            50)
            y = np.linspace(st.session_state["3d_surfs"][0]["range"][0], st.session_state["3d_surfs"][0]["range"][1],
                            50)
            X_grid, Y_grid = np.meshgrid(x, y)
            Z1 = f1(X_grid, Y_grid)
            Z2 = f2(X_grid, Y_grid)
            mask = np.abs(Z1 - Z2) < 0.3

            fig.add_trace(go.Scatter3d(
                x=X_grid[mask], y=Y_grid[mask], z=Z1[mask],
                mode='lines',
                line=dict(color="red", width=4),
                name="曲面交线（示意）"
            ))
        except:
            st.warning("曲面交线示意绘制失败")

    fig.update_layout(
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.8))
        ),
        height=600
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)