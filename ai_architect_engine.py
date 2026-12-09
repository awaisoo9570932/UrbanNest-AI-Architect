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

# MODEL 1: Computer Vision Plot & Terrain Scanner (PIL + NumPy)
def cv_analyze_plot(pil_image, length_ft, width_ft):
    rgb_img = pil_image.convert("RGB")
    gray_img = rgb_img.convert("L")
    
    # Edge & Contour Detection using Sobel/Find_Edges filter
    edges_img = gray_img.filter(ImageFilter.FIND_EDGES)
    edges_np = np.array(edges_img)
    img_np = np.array(rgb_img)
    
    # Overlay detected edges in Architectural Gold (#F59E0B)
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

# MODEL 2: Real-Scale Lahore Property ML Model (5,000 Samples)
def train_and_predict_lahore_price(location, marla, is_corner, is_main_road, is_park_facing):
    society_profiles = {
        "Raiwind Road / Ali Town": {"base": 1850000, "std": 120000},
        "Lake City": {"base": 2650000, "std": 180000},
        "Bahria Town": {"base": 2950000, "std": 220000},
        "Wapda Town": {"base": 3400000, "std": 250000},
        "Johar Town": {"base": 3750000, "std": 280000},
        "DHA Lahore": {"base": 5800000, "std": 450000}
    }
    area_codes = {k: i+1 for i, k in enumerate(society_profiles.keys())}
    
    np.random.seed(42)
    n_samples = 5000
    loc_list = np.random.choice(list(society_profiles.keys()), n_samples)
    marla_list = np.random.choice([3, 5, 7, 10, 12, 15, 20, 40], n_samples)
    corner_list = np.random.binomial(1, 0.25, n_samples)
    main_rd_list = np.random.binomial(1, 0.20, n_samples)
    park_list = np.random.binomial(1, 0.18, n_samples)
    
    X_data, y_data = [], []
    for i in range(n_samples):
        prof = society_profiles[loc_list[i]]
        rate = np.random.normal(prof["base"], prof["std"])
        premium = 1.0 + (0.08 * corner_list[i]) + (0.12 * main_rd_list[i]) + (0.06 * park_list[i])
        size_adj = 0.94 if marla_list[i] >= 20 else 1.0
        total_price = max(1500000, rate * marla_list[i] * premium * size_adj)
        
        X_data.append([area_codes[loc_list[i]], marla_list[i], corner_list[i], main_rd_list[i], park_list[i]])
        y_data.append(total_price)
        
    X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=42)
    model = GradientBoostingRegressor(n_estimators=150, learning_rate=0.07, max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    
    accuracy_pct = round(r2_score(y_test, model.predict(X_test)) * 100, 2)
    pred_price = model.predict([[area_codes[location], marla, int(is_corner), int(is_main_road), int(is_park_facing)]])[0]
    return pred_price, accuracy_pct

# MODEL 3: AI Smart Budget Advisor
def ai_budget_advisor(total_sqft, construction_budget_pkr):
    options = [
        ("Double Story (2 Floors) - Grey Structure", 2, "Grey", total_sqft * 2 * 0.85 * 2850),
        ("Double Story (2 Floors) - A-Class Complete", 2, "Turnkey", total_sqft * 2 * 0.85 * 5300),
        ("Triple Story (3 Floors) - Grey Structure", 3, "Grey", total_sqft * 3 * 0.85 * 2850),
        ("Triple Story (3 Floors) - A-Class Complete", 3, "Turnkey", total_sqft * 3 * 0.85 * 5300),
        ("5-Story Commercial/Apt Plaza - Grey Structure", 5, "Grey", total_sqft * 5 * 0.85 * 3100),
        ("5-Story Commercial/Apt Plaza - Turnkey", 5, "Turnkey", total_sqft * 5 * 0.85 * 5600),
    ]
    affordable = [opt for opt in options if opt[3] <= construction_budget_pkr]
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
    ax.add_patch(patches.Rectangle((0, 0), width_ft, length_ft, linewidth=3.5, edgecolor='#F59E0B', facecolor='#1E293B'))
    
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
            (0, 0, w_left, p_h, '#334155', f"CAR PORCH\n({w_left}' × {p_h}')"),
            (w_left, 0, w_right, p_h, '#1E3A8A', f"DRAWING ROOM\n({w_right}' × {p_h}')"),
            (0, p_h, w_lounge, l_h, '#0F766E', f"TV LOUNGE & STAIRS\n({w_lounge}' × {l_h}')"),
            (w_lounge, p_h, w_kit, l_h, '#9A3412', f"KITCHEN\n({w_kit}' × {l_h}')"),
            (0, p_h+l_h, w_half, b_h, '#312E81', f"MASTER BED 1\n({w_half}' × {b_h}')"),
            (w_half, p_h+l_h, w_half, b_h, '#312E81', f"BEDROOM 2\n({w_half}' × {b_h}')")
        ]
        title_txt = f"2D ARCHITECTURAL BLUEPRINT ({num_floors}-STORY)"
    else:
        s_h = round(length_ft * 0.24, 1)
        c_h = round(length_ft * 0.22, 1)
        a_h = round(length_ft - s_h - c_h, 1)
        w_half = round(width_ft * 0.50, 1)
        rooms = [
            (0, 0, width_ft, s_h, '#334155', f"COMMERCIAL SHOPS & PARKING ({width_ft}' × {s_h}')"),
            (0, s_h, width_ft*0.4, c_h, '#B45309', f"ELEVATOR & STAIRS\n({round(width_ft*0.4,1)}' × {c_h}')"),
            (width_ft*0.4, s_h, width_ft*0.6, c_h, '#0F766E', f"MAIN LOBBY\n({round(width_ft*0.6,1)}' × {c_h}')"),
            (0, s_h+c_h, w_half, a_h, '#1E3A8A', f"APARTMENT UNIT A\n({w_half}' × {a_h}')"),
            (w_half, s_h+c_h, w_half, a_h, '#1E3A8A', f"APARTMENT UNIT B\n({w_half}' × {a_h}')")
        ]
        title_txt = "2D ARCHITECTURAL BLUEPRINT (5-STORY PLAZA)"

    for (x, y, w, h, color, label) in rooms:
        ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.8, edgecolor='#CBD5E1', facecolor=color))
        ax.text(x + w/2, y + h/2, label, color='#F8FAFC', ha='center', va='center', fontsize=8, fontweight='bold')

    ax.set_xlim(-2, width_ft + 2)
    ax.set_ylim(-2, length_ft + 2)
    ax.set_xlabel(f"Width: {width_ft} ft", color='#F59E0B', fontsize=9.5, fontweight='bold')
    ax.set_ylabel(f"Length: {length_ft} ft", color='#F59E0B', fontsize=9.5, fontweight='bold')
    ax.set_title(title_txt, color='#FFFFFF', fontsize=10.5, fontweight='bold', pad=10)
    ax.tick_params(colors='#94A3B8')
    plt.tight_layout()
    return fig

# MODEL 5: Free AI Image Generator (3 Photorealistic Designs)
def generate_3_ai_house_designs(marla, num_floors, color_theme, budget_crore):
    story_text = f"{num_floors}-story modern Pakistani luxury house" if num_floors <= 3 else "5-story modern commercial and residential apartment plaza building"
    luxury_level = "ultra luxury architectural elevation, warm LED exterior lights, landscaped driveway" if budget_crore >= 1.5 else "clean modern smart-budget architectural elevation, neat front gate"
    
    styles = [
        ("Option 1: Modern Minimalist", f"Photorealistic front elevation architecture of a {story_text} on a {marla} marla plot in Lahore, {color_theme} color exterior, flat roof cantilever, glass balconies, {luxury_level}, 8k architectural photography, daylight"),
        ("Option 2: Contemporary Wood & Glass", f"Photorealistic exterior 3D render of a {story_text} on a {marla} marla plot, {color_theme} paint with wooden louvers and large tempered glass windows, modern Pakistani architecture, {luxury_level}, sunny day, 8k"),
        ("Option 3: Classic Spanish / Royal Villa", f"Photorealistic front view of a grand {story_text} on a {marla} marla plot, {color_theme} exterior with classic arches, designer boundary wall and gate, {luxury_level}, architectural digest style, 8k")
    ]
    
    results = []
    for idx, (title, prompt) in enumerate(styles):
        encoded_prompt = urllib.parse.quote(prompt)
        seed = 100 + idx + int(marla * 10) + num_floors
        img_url = f"https://pollinations.ai{encoded_prompt}?width=768&height=512&seed={seed}&nologo=true"
        try:
            resp = requests.get(img_url, timeout=25)
            if resp.status_code == 200:
                img = Image.open(BytesIO(resp.content))
                results.append((title, img, None))
            else:
                results.append((title, None, img_url))
        except Exception:
            results.append((title, None, img_url))
    return results
