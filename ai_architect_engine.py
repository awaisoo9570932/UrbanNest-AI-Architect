import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageStat

# ==========================================
# MODEL 1: Plot Image Analyzer
# ==========================================
def analyze_plot_image(pil_image, length_ft, width_ft):
    w, h = pil_image.size
    stat = ImageStat.Stat(pil_image.convert("L"))
    brightness = stat.mean[0]
    
    lighting_status = "Good Daylight" if brightness > 75 else "Low Light / Evening"
    total_sqft = length_ft * width_ft
    marla = total_sqft / 225.0
    
    return {
        "resolution": f"{w} × {h} px",
        "lighting": lighting_status,
        "total_sqft": total_sqft,
        "marla": round(marla, 2),
        "plot_type": "Corner / Wide Front" if width_ft >= 35 else "Standard Residential Front"
    }

# ==========================================
# MODEL 2: Lahore Plot Price ML Predictor
# ==========================================
def train_and_predict_price(location, marla):
    area_map = {
        "Raiwind Road / Ali Town": 1,
        "Lake City": 2,
        "Bahria Town": 3,
        "Wapda Town": 4,
        "Johar Town": 5,
        "DHA Lahore": 6
    }
    base_per_marla = {1: 1850000, 2: 2650000, 3: 2850000, 4: 3300000, 5: 3600000, 6: 5600000}
    
    X_train = []
    y_train = []
    np.random.seed(42)
    marla_samples = [3, 5, 7, 10, 15, 20]
    for code, rate in base_per_marla.items():
        for m in marla_samples:
            noise = np.random.uniform(0.96, 1.04)
            X_train.append([code, m])
            y_train.append(rate * m * noise)
            
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    loc_code = area_map[location]
    predicted_price = model.predict([[loc_code, marla]])[0]
    return predicted_price

# ==========================================
# MODEL 3A: Dynamic 2D Floor Plan (Naqsha)
# ==========================================
def generate_2d_floorplan(length_ft, width_ft, num_floors):
    fig, ax = plt.subplots(figsize=(6, 7.5))
    fig.patch.set_facecolor('#0F172A')
    ax.set_facecolor('#1E293B')
    
    outer = patches.Rectangle((0, 0), width_ft, length_ft, linewidth=3, edgecolor='#F59E0B', facecolor='#1E293B')
    ax.add_patch(outer)
    
    if num_floors <= 3:
        porch_h = length_ft * 0.22
        lounge_h = length_ft * 0.38
        bed_h = length_ft * 0.40
        
        ax.add_patch(patches.Rectangle((0, 0), width_ft*0.55, porch_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#334155'))
        ax.text(width_ft*0.275, porch_h*0.5, "CAR PORCH\n& GATE", color='#F8FAFC', ha='center', va='center', fontsize=8, fontweight='bold')
        
        ax.add_patch(patches.Rectangle((width_ft*0.55, 0), width_ft*0.45, porch_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#1E3A8A'))
        ax.text(width_ft*0.775, porch_h*0.5, "DRAWING\nROOM", color='#F8FAFC', ha='center', va='center', fontsize=8, fontweight='bold')
        
        ax.add_patch(patches.Rectangle((0, porch_h), width_ft*0.65, lounge_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#0F766E'))
        ax.text(width_ft*0.325, porch_h + lounge_h*0.5, "CENTRAL TV LOUNGE\n& STAIRCASE", color='#F8FAFC', ha='center', va='center', fontsize=8.5, fontweight='bold')
        
        ax.add_patch(patches.Rectangle((width_ft*0.65, porch_h), width_ft*0.35, lounge_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#9A3412'))
        ax.text(width_ft*0.825, porch_h + lounge_h*0.5, "MODERN\nKITCHEN", color='#F8FAFC', ha='center', va='center', fontsize=8, fontweight='bold')
        
        ax.add_patch(patches.Rectangle((0, porch_h+lounge_h), width_ft*0.5, bed_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#312E81'))
        ax.text(width_ft*0.25, porch_h+lounge_h + bed_h*0.5, "MASTER BED 1\n+ ATTACHED BATH", color='#F8FAFC', ha='center', va='center', fontsize=8, fontweight='bold')
        
        ax.add_patch(patches.Rectangle((width_ft*0.5, porch_h+lounge_h), width_ft*0.5, bed_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#312E81'))
        ax.text(width_ft*0.75, porch_h+lounge_h + bed_h*0.5, "BEDROOM 2\n+ ATTACHED BATH", color='#F8FAFC', ha='center', va='center', fontsize=8, fontweight='bold')
        
        title_txt = f"GROUND FLOOR BLUEPRINT ({num_floors}-STORY RESIDENCE)"
    else:
        parking_h = length_ft * 0.25
        core_h = length_ft * 0.25
        apt_h = length_ft * 0.50
        
        ax.add_patch(patches.Rectangle((0, 0), width_ft, parking_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#334155'))
        ax.text(width_ft*0.5, parking_h*0.5, "FRONT COMMERCIAL SHOPS / DROP-OFF", color='#F8FAFC', ha='center', va='center', fontsize=8.5, fontweight='bold')
        
        ax.add_patch(patches.Rectangle((0, parking_h), width_ft*0.4, core_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#B45309'))
        ax.text(width_ft*0.2, parking_h + core_h*0.5, "ELEVATOR &\nFIRE STAIRS", color='#F8FAFC', ha='center', va='center', fontsize=8, fontweight='bold')
        
        ax.add_patch(patches.Rectangle((width_ft*0.4, parking_h), width_ft*0.6, core_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#0F766E'))
        ax.text(width_ft*0.7, parking_h + core_h*0.5, "LOBBY & RECEPTION", color='#F8FAFC', ha='center', va='center', fontsize=8, fontweight='bold')
        
        ax.add_patch(patches.Rectangle((0, parking_h+core_h), width_ft*0.5, apt_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#1E3A8A'))
        ax.text(width_ft*0.25, parking_h+core_h + apt_h*0.5, "APARTMENT UNIT A\n(2 BED + LOUNGE)", color='#F8FAFC', ha='center', va='center', fontsize=8, fontweight='bold')
        
        ax.add_patch(patches.Rectangle((width_ft*0.5, parking_h+core_h), width_ft*0.5, apt_h, linewidth=1.5, edgecolor='#94A3B8', facecolor='#1E3A8A'))
        ax.text(width_ft*0.75, parking_h+core_h + apt_h*0.5, "APARTMENT UNIT B\n(2 BED + LOUNGE)", color='#F8FAFC', ha='center', va='center', fontsize=8, fontweight='bold')
        
        title_txt = "TYPICAL FLOOR BLUEPRINT (5-STORY PLAZA)"

    ax.set_xlim(-2, width_ft + 2)
    ax.set_ylim(-2, length_ft + 2)
    ax.set_xlabel(f"Plot Width: {width_ft} ft", color='#F59E0B', fontsize=10, fontweight='bold')
    ax.set_ylabel(f"Plot Length: {length_ft} ft", color='#F59E0B', fontsize=10, fontweight='bold')
    ax.set_title(title_txt, color='#FFFFFF', fontsize=11, fontweight='bold', pad=12)
    ax.tick_params(colors='#94A3B8')
    plt.tight_layout()
    return fig

# ==========================================
# MODEL 3B: 3D Exterior Elevation Preview
# ==========================================
def generate_exterior_preview(num_floors, palette_colors):
    primary_c, accent_c, highlight_c = palette_colors
    fig, ax = plt.subplots(figsize=(6, 6.5))
    fig.patch.set_facecolor('#0F172A')
    ax.set_facecolor('#1E293B')
    
    ax.add_patch(patches.Rectangle((0, 0), 10, 0.8, facecolor='#334155'))
    
    floor_h = 1.6
    building_w = 6.4
    start_x = 1.8
    
    for f in range(num_floors):
        y = 0.8 + (f * floor_h)
        ax.add_patch(patches.Rectangle((start_x, y), building_w, floor_h, linewidth=1.5, edgecolor='#0F172A', facecolor=primary_c))
        ax.add_patch(patches.Rectangle((start_x + building_w - 1.4, y), 1.4, floor_h, facecolor=accent_c))
        ax.add_patch(patches.Rectangle((start_x - 0.2, y + floor_h - 0.15), building_w + 0.4, 0.15, facecolor=highlight_c))
        
        if f == 0:
            ax.add_patch(patches.Rectangle((start_x + 0.6, y), 1.8, 1.1, facecolor=highlight_c, edgecolor='#0F172A'))
            ax.add_patch(patches.Rectangle((start_x + 3.0, y + 0.35), 1.4, 0.8, facecolor='#38BDF8', edgecolor='#0F172A'))
        else:
            ax.add_patch(patches.Rectangle((start_x + 0.6, y + 0.35), 1.6, 0.85, facecolor='#38BDF8', edgecolor='#0F172A'))
            ax.add_patch(patches.Rectangle((start_x + 2.8, y + 0.35), 1.6, 0.85, facecolor='#38BDF8', edgecolor='#0F172A'))
            ax.add_patch(patches.Rectangle((start_x, y), building_w - 1.4, 0.35, facecolor='#93C5FD', alpha=0.5))

    top_y = 0.8 + (num_floors * floor_h)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, max(top_y + 1.5, 6))
    ax.axis('off')
    ax.set_title(f"3D FRONT ELEVATION PREVIEW ({num_floors}-STORY)", color='#F8FAFC', fontsize=11, fontweight='bold', pad=10)
    plt.tight_layout()
    return fig

# ==========================================
# MODEL 4 & 5: Cost & Timeline Estimator
# ==========================================
def calculate_cost_and_timeline(total_sqft, num_floors, finishing_type):
    covered_area = total_sqft * num_floors * 0.85
    rate_per_sqft = 2850 if "Grey" in finishing_type else 5300
    construction_cost = covered_area * rate_per_sqft
    
    materials = {
        "Bricks, Sand & Crush": construction_cost * 0.28,
        "Cement & Steel (Sariya)": construction_cost * 0.32,
        "Labor & Contractor": construction_cost * 0.22,
        "Finishing (Tiles, Paint, Wood)" if "A-Class" in finishing_type else "Plumbing & Electrical Piping": construction_cost * 0.18
    }
    
    months = round(3.5 + (num_floors * 2.4) + (2.5 if "A-Class" in finishing_type else 0))
    return covered_area, construction_cost, materials, months
