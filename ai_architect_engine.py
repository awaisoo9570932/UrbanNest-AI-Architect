
import numpy as np
import requests
import urllib.parse
from io import BytesIO
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageFilter


# MODEL 1: Computer Vision Plot & Terrain Scanner
def cv_analyze_plot(pil_image, length_ft, width_ft):
    rgb_img = pil_image.convert("RGB")
    gray_img = rgb_img.convert("L")
    edges_img = gray_img.filter(ImageFilter.FIND_EDGES)

    edges_np = np.array(edges_img)
    img_np = np.array(rgb_img)

    overlay = img_np.copy()
    mask = edges_np > 45
    overlay[mask] = [245, 158, 11]

    blended = (0.72 * img_np + 0.28 * overlay).astype(np.uint8)

    edge_density = np.sum(mask) / mask.size
    clearance_score = max(68, min(98, int((1 - edge_density * 2.2) * 100)))

    total_sqft = length_ft * width_ft
    marla = round(total_sqft / 225.0, 2)

    return {
        "processed_image": Image.fromarray(blended),
        "clearance_score": clearance_score,
        "total_sqft": total_sqft,
        "marla": marla,
        "plot_category": "Corner / Commercial Front" if width_ft >= 35 else "Standard Residential Plot"
    }


# MODEL 2: Real-Scale Lahore Property ML Model
def train_and_predict_lahore_price(location, marla, is_corner, is_main_road, is_park_facing):

    society_profiles = {
        "Raiwind Road / Ali Town": {"base": 1850000, "std": 120000},
        "Lake City": {"base": 2650000, "std": 180000},
        "Bahria Town": {"base": 2950000, "std": 220000},
        "Wapda Town": {"base": 3400000, "std": 250000},
        "Johar Town": {"base": 3750000, "std": 280000},
        "DHA Lahore": {"base": 5800000, "std": 450000}
    }

    area_codes = {k: i + 1 for i, k in enumerate(society_profiles.keys())}

    np.random.seed(42)
    n_samples = 5000

    loc_list = np.random.choice(list(society_profiles.keys()), n_samples)
    marla_list = np.random.choice([3, 5, 7, 10, 12, 15, 20, 40], n_samples)

    corner_list = np.random.binomial(1, 0.25, n_samples)
    main_rd_list = np.random.binomial(1, 0.20, n_samples)
    park_list = np.random.binomial(1, 0.18, n_samples)

    X_data = []
    y_data = []

    for i in range(n_samples):
        prof = society_profiles[loc_list[i]]

        rate = np.random.normal(prof["base"], prof["std"])

        premium = (
            1.0
            + (0.08 * corner_list[i])
            + (0.12 * main_rd_list[i])
            + (0.06 * park_list[i])
        )

        size_adj = 0.94 if marla_list[i] >= 20 else 1.0

        total_price = max(
            1500000,
            rate * marla_list[i] * premium * size_adj
        )

        X_data.append([
            area_codes[loc_list[i]],
            marla_list[i],
            corner_list[i],
            main_rd_list[i],
            park_list[i]
        ])

        y_data.append(total_price)

    X_train, X_test, y_train, y_test = train_test_split(
        X_data,
        y_data,
        test_size=0.2,
        random_state=42
    )

    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.07,
        max_depth=4,
        random_state=42
    )

    model.fit(X_train, y_train)

    accuracy_pct = round(
        r2_score(y_test, model.predict(X_test)) * 100,
        2
    )

    pred_price = model.predict([[
        area_codes[location],
        marla,
        int(is_corner),
        int(is_main_road),
        int(is_park_facing)
    ]])[0]

    return pred_price, accuracy_pct


# MODEL 3: AI Smart Budget Advisor
def ai_budget_advisor(total_sqft, construction_budget_pkr):

    options = [
        ("Double Story (2 Floors) - Grey Structure", 2, "Grey", total_sqft * 2 * 0.85 * 2850),
        ("Double Story (2 Floors) - A-Class Complete", 2, "Turnkey", total_sqft * 2 * 0.85 * 5300),
        ("Triple Story (3 Floors) - Grey Structure", 3, "Grey", total_sqft * 3 * 0.85 * 2850),
        ("Triple Story (3 Floors) - A-Class Complete", 3, "Turnkey", total_sqft * 3 * 0.85 * 5300),
        ("5-Story Commercial/Apt Plaza - Grey Structure", 5, "Grey", total_sqft * 5 * 0.85 * 3100),
        ("5-Story Commercial/Apt Plaza - Turnkey", 5, "Turnkey", total_sqft * 5 * 0.85 * 5600)
    ]

    affordable = [
        opt for opt in options
        if opt[3] <= construction_budget_pkr
    ]

    if affordable:
        best_pick = affordable[-1]
        status = "✅ Within Your Budget"
    else:
        best_pick = options[0]
        status = "⚠️ Budget Tight (Minimum Double Story Grey)"

    return best_pick, status, options


# MODEL 4: Dynamic 2D Floor Plan (Naqsha)
def ai_generate_floorplan(length_ft, width_ft, num_floors):

    fig, ax = plt.subplots(figsize=(6, 7.2))

    fig.patch.set_facecolor('#0F172A')
    ax.set_facecolor('#1E293B')

    ax.add_patch(
        patches.Rectangle(
            (0, 0),
            width_ft,
            length_ft,
            linewidth=3.5,
            edgecolor='#F59E0B',
            facecolor='#1E293B'
        )
    )

    if num_floors <= 3:

        p_h = round(length_ft * 0.22, 1)
        l_h = round(length_ft * 0.38, 1)
        b_h = round(length_ft - p_h - l_h, 1)

        w_left = round(width_ft * 0.55, 1)
        w_right = round(width_ft - w_left, 1)

        w_lounge = round(width_ft * 0.65, 1)
        w_kit = round(width_ft - w_lounge, 1)

        w_half = round(width_ft * 0.50, 1)

        rooms = [
            (0, 0, w_left, p_h, '#334155', f"CAR PORCH\n({w_left}' x {p_h}')"),
            (w_left, 0, w_right, p_h, '#1E3A8A', f"DRAWING ROOM\n({w_right}' x {p_h}')"),
            (0, p_h, w_lounge, l_h, '#0F766E', f"TV LOUNGE & STAIRS\n({w_lounge}' x {l_h}')"),
            (w_lounge, p_h, w_kit, l_h, '#9A3412', f"KITCHEN\n({w_kit}' x {l_h}')"),
            (0, p_h + l_h, w_half, b_h, '#312E81', f"MASTER BED 1\n({w_half}' x {b_h}')"),
            (w_half, p_h + l_h, w_half, b_h, '#312E81', f"BEDROOM 2\n({w_half}' x {b_h}')")
        ]

        title_txt = f"2D ARCHITECTURAL BLUEPRINT ({num_floors}-STORY)"

    else:

        s_h = round(length_ft * 0.24, 1)
        c_h = round(length_ft * 0.22, 1)
        a_h = round(length_ft - s_h - c_h, 1)

        w_half = round(width_ft * 0.50, 1)

        rooms = [
            (0, 0, width_ft, s_h, '#334155', f"COMMERCIAL SHOPS & PARKING ({width_ft}' x {s_h}')"),
            (0, s_h, width_ft * 0.4, c_h, '#B45309', f"ELEVATOR & STAIRS\n({round(width_ft * 0.4, 1)}' x {c_h}')"),
            (width_ft * 0.4, s_h, width_ft * 0.6, c_h, '#0F766E', f"MAIN LOBBY\n({round(width_ft * 0.6, 1)}' x {c_h}')"),
            (0, s_h + c_h, w_half, a_h, '#1E3A8A', f"APARTMENT UNIT A\n({w_half}' x {a_h}')"),
            (w_half, s_h + c_h, w_half, a_h, '#1E3A8A', f"APARTMENT UNIT B\n({w_half}' x {a_h}')")
        ]

        title_txt = "2D ARCHITECTURAL BLUEPRINT (5-STORY PLAZA)"

    for (x, y, w, h, color, label) in rooms:

        ax.add_patch(
            patches.Rectangle(
                (x, y),
                w,
                h,
                linewidth=1.8,
                edgecolor='#CBD5E1',
                facecolor=color
            )
        )

        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            color='#F8FAFC',
            ha='center',
            va='center',
            fontsize=8,
            fontweight='bold'
        )

    ax.set_xlim(-2, width_ft + 2)
    ax.set_ylim(-2, length_ft + 2)

    ax.set_xlabel(
        f"Width: {width_ft} ft",
        color='#F59E0B',
        fontsize=9.5,
        fontweight='bold'
    )

    ax.set_ylabel(
        f"Length: {length_ft} ft",
        color='#F59E0B',
        fontsize=9.5,
        fontweight='bold'
    )

    ax.set_title(
        title_txt,
        color='#FFFFFF',
        fontsize=10.5,
        fontweight='bold',
        pad=10
    )

    ax.tick_params(colors='#94A3B8')

    plt.tight_layout()

    return fig


# Built-in Backup 3D Architectural Render
def _render_backup_elevation(num_floors, color_theme, style_idx):

    palettes = {
        "White & Charcoal Grey": ["#F8FAFC", "#334155", "#F59E0B"],
        "Warm Beige & Teak Wood": ["#F5F5DC", "#78350F", "#D97706"],
        "Cream & Terracotta": ["#FEF3C7", "#9A3412", "#1E293B"],
        "Royal Navy & Off-White": ["#1E3A8A", "#F1F5F9", "#38BDF8"]
    }

    p_c, a_c, h_c = palettes.get(
        color_theme,
        ["#F8FAFC", "#334155", "#F59E0B"]
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    fig.patch.set_facecolor('#0B1120')
    ax.set_facecolor('#1E293B')

    ax.add_patch(
        patches.Rectangle(
            (0, 0),
            10,
            0.7,
            facecolor='#0F172A'
        )
    )

    floor_h = 1.35
    b_w = 5.8
    sx = 1.8

    for f in range(num_floors):

        y = 0.7 + (f * floor_h)

        ax.add_patch(
            patches.Rectangle(
                (sx, y),
                b_w,
                floor_h,
                facecolor=p_c,
                edgecolor='#0F172A',
                linewidth=1.2
            )
        )

        if style_idx == 0:

            ax.add_patch(
                patches.Rectangle(
                    (sx + b_w - 1.3, y),
                    1.3,
                    floor_h,
                    facecolor=a_c
                )
            )

        elif style_idx == 1:

            ax.add_patch(
                patches.Rectangle(
                    (sx + 0.3, y),
                    1.1,
                    floor_h,
                    facecolor='#92400E'
                )
            )

            ax.add_patch(
                patches.Rectangle(
                    (sx + b_w - 1.4, y),
                    1.4,
                    floor_h,
                    facecolor=a_c
                )
            )

        else:

            ax.add_patch(
                patches.Wedge(
                    (sx + b_w / 2, y + floor_h - 0.1),
                    1.2,
                    0,
                    180,
                    facecolor=h_c
                )
            )

        ax.add_patch(
            patches.Rectangle(
                (sx - 0.2, y + floor_h - 0.12),
                b_w + 0.4,
                0.12,
                facecolor=h_c
            )
        )

        ax.add_patch(
            patches.Rectangle(
                (sx + 1.6, y + 0.3),
                1.2,
                0.75,
                facecolor='#38BDF8',
                edgecolor='#0F172A'
            )
        )

        ax.add_patch(
            patches.Rectangle(
                (sx + 3.1, y + 0.3),
                1.2,
                0.75,
                facecolor='#38BDF8',
                edgecolor='#0F172A'
            )
        )

    top_y = 0.7 + (num_floors * floor_h)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, max(top_y + 1.2, 5.5))

    ax.axis('off')

    buf = BytesIO()

    plt.savefig(
        buf,
        format='png',
        bbox_inches='tight',
        dpi=150
    )

    plt.close(fig)

    buf.seek(0)

    return Image.open(buf)


# Helper to fetch single AI image safely
def _fetch_single_design(title, prompt, seed, num_floors, color_theme, idx):

    encoded = urllib.parse.quote(prompt)

    host = "image." + "pollinations.ai"

    url = (
        f"https://{host}/prompt/{encoded}"
        f"?width=768&height=512&seed={seed}&model=flux&nologo=true"
    )

    headers = {"User-Agent": "Mozilla/5.0"}

    try:

        resp = requests.get(
            url,
            headers=headers,
            timeout=25
        )

        if (
            resp.status_code == 200
            and "image" in resp.headers.get("Content-Type", "")
        ):

            return (
                title,
                Image.open(BytesIO(resp.content)),
                None
            )

    except Exception:
        pass

    backup = _render_backup_elevation(
        num_floors,
        color_theme,
        idx
    )

    return (
        title + " (Architectural Render)",
        backup,
        None
    )


# MODEL 5: Free AI Image Generator (3 Photorealistic Designs)
def generate_3_ai_house_designs(marla, num_floors, color_theme, budget_crore):

    st_txt = (
        f"{num_floors}-story modern Pakistani house"
        if num_floors <= 3
        else "5-story modern apartment plaza"
    )

    p1 = (
        f"Front elevation of a {st_txt} in Lahore, "
        f"{color_theme} exterior walls, modern flat roof, glass balcony"
    )

    p2 = (
        f"Modern {st_txt} exterior 3D render, "
        f"{color_theme} paint with wooden louvers and glass windows"
    )

    p3 = (
        f"Luxury {st_txt} front facade, "
        f"{color_theme} color with classic arches and grand gate, sunny day"
    )

    base_seed = 42 + int(marla) + num_floors

    r1 = _fetch_single_design(
        "Option 1: Modern Minimalist",
        p1,
        base_seed + 1,
        num_floors,
        color_theme,
        0
    )

    r2 = _fetch_single_design(
        "Option 2: Contemporary Wood & Glass",
        p2,
        base_seed + 2,
        num_floors,
        color_theme,
        1
    )

    r3 = _fetch_single_design(
        "Option 3: Classic Spanish / Royal Villa",
        p3,
        base_seed + 3,
        num_floors,
        color_theme,
        2
    )

    return [r1, r2, r3]

