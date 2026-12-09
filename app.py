import streamlit as st
from PIL import Image
from ai_architect_engine import (
    analyze_plot_image,
    train_and_predict_price,
    generate_2d_floorplan,
    generate_exterior_preview,
    calculate_cost_and_timeline
)

# 1. Page Configuration
st.set_page_config(
    page_title="UrbanNest AI | Lahore Property & Architecture Suite",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom PropTech Dark & Gold CSS
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0F172A 0%, #111827 100%);
        color: #F8FAFC;
    }
    .hero-box {
        background: linear-gradient(90deg, #1E293B 0%, #0F172A 100%);
        border-left: 5px solid #F59E0B;
        padding: 22px 28px;
        border-radius: 12px;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.4);
        margin-bottom: 22px;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #94A3B8;
        margin-top: 5px;
    }
    .gold-badge {
        background-color: rgba(245, 158, 11, 0.15);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.4);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.76rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 8px;
    }
    .metric-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-top: 3px solid #F59E0B;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.25);
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 5px 0;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #34D399;
        font-weight: 500;
    }
    section[data-testid="stSidebar"] {
        background-color: #0B1120;
        border-right: 1px solid #1E293B;
    }
</style>
""", unsafe_allow_html=True)

# 3. Hero Banner
st.markdown("""
<div class="hero-box">
    <div class="gold-badge">✨ AI PROPTECH & ARCHITECTURE SUITE • LAHORE</div>
    <div class="hero-title">🏛️ UrbanNest AI Architect</div>
    <div class="hero-subtitle">Upload or capture an empty plot to get ML Valuation, 2D Floor Plan (Naqsha), Color-Coded Elevation & Construction Timeline</div>
</div>
""", unsafe_allow_html=True)

# 4. Sidebar Inputs
with st.sidebar:
    st.markdown("### 📷 1. Plot Image Source")
    input_method = st.radio("Choose Input:", ["📁 Upload Photo", "📷 Live Camera"], horizontal=True)
    
    plot_file = None
    if input_method == "📁 Upload Photo":
        plot_file = st.file_uploader("Upload Empty Plot (JPG/PNG)", type=["jpg", "jpeg", "png"])
    else:
        plot_file = st.camera_input("Capture Live Site Photo")

    st.divider()
    st.markdown("### 📐 2. Plot Location & Size")
    location = st.selectbox(
        "Lahore Area / Society",
        ["Raiwind Road / Ali Town", "Bahria Town", "DHA Lahore", "Johar Town", "Wapda Town", "Lake City"]
    )
    c1, c2 = st.columns(2)
    with c1:
        length_ft = st.number_input("Length (ft)", min_value=15, max_value=300, value=45)
    with c2:
        width_ft = st.number_input("Width (ft)", min_value=15, max_value=300, value=25)

    st.divider()
    st.markdown("### 🏗️ 3. Building & Color Choice")
    floors = st.selectbox(
        "Number of Floors",
        ["Double Story (2 Floors)", "Triple Story (3 Floors)", "5-Story Commercial/Apartment Plaza"]
    )
    color_theme = st.selectbox(
        "Exterior Color Theme",
        ["Modern White & Charcoal Grey", "Warm Beige & Teak Wood", "Classic Cream & Terracotta", "Royal Navy & Off-White"]
    )
    finishing_type = st.radio(
        "Construction Quality",
        ["Grey Structure", "A-Class Turnkey (Complete)"]
    )

# Map Selections
num_floors = 2 if "2 Floors" in floors else (3 if "3 Floors" in floors else 5)
palette_map = {
    "Modern White & Charcoal Grey": ["#F8FAFC", "#334155", "#F59E0B"],
    "Warm Beige & Teak Wood": ["#F5F5DC", "#78350F", "#D97706"],
    "Classic Cream & Terracotta": ["#FEF3C7", "#9A3412", "#1E293B"],
    "Royal Navy & Off-White": ["#1E3A8A", "#F1F5F9", "#38BDF8"]
}

# 5. Run All 5 AI & Calculation Models
total_sqft = length_ft * width_ft
marla = total_sqft / 225.0
plot_price = train_and_predict_price(location, marla)
covered_area, construction_cost, materials, est_months = calculate_cost_and_timeline(total_sqft, num_floors, finishing_type)
total_project_budget = plot_price + construction_cost

# 6. Top 4 KPI Cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Plot Area</div>
        <div class="metric-value">{marla:.1f} Marla</div>
        <div class="metric-sub">✓ {total_sqft:,} Sq. Ft. ({width_ft}×{length_ft} ft)</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">ML Plot Valuation</div>
        <div class="metric-value">PKR {plot_price/10000000:.2f} Cr</div>
        <div class="metric-sub">📍 {location}</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Construction Cost</div>
        <div class="metric-value">PKR {construction_cost/100000:.1f} Lac</div>
        <div class="metric-sub">🏗️ {int(covered_area):,} Sq. Ft. ({finishing_type})</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Completion Time</div>
        <div class="metric-value">{est_months} Months</div>
        <div class="metric-sub">🏢 {num_floors}-Floor Schedule</div>
    </div>""", unsafe_allow_html=True)

st.write("")

# 7. Main Interactive Dashboard
left_col, right_col = st.columns([1, 1.4], gap="large")

with left_col:
    st.markdown("#### 📸 Site Image Verification")
    if plot_file is not None:
        img = Image.open(plot_file)
        st.image(img, use_container_width=True)
        info = analyze_plot_image(img, length_ft, width_ft)
        st.success(f"✅ Verified | {info['plot_type']} | {info['lighting']} ({info['resolution']})")
    else:
        st.info("👈 Upload a plot photo or open Live Camera from the sidebar to verify your site.")

with right_col:
    tab1, tab2, tab3 = st.tabs(["📐 2D Floor Plan (Naqsha)", "🎨 3D Elevation & Colors", "💰 Cost & Material Split"])
    
    with tab1:
        fig_plan = generate_2d_floorplan(length_ft, width_ft, num_floors)
        st.pyplot(fig_plan)
        
    with tab2:
        st.caption(f"Selected Theme: **{color_theme}**")
        fig_elev = generate_exterior_preview(num_floors, palette_map[color_theme])
        st.pyplot(fig_elev)
        
    with tab3:
        st.markdown(f"#### Total Turnkey Budget (Land + Construction): :orange[PKR {total_project_budget/10000000:.2f} Crore]")
        st.write(f"**• Estimated Plot Price:** PKR {plot_price:,.0f}")
        st.write(f"**• Construction Cost ({num_floors} Floors):** PKR {construction_cost:,.0f}")
        st.divider()
        st.markdown("##### 📦 Construction Material & Labor Breakdown")
        for item, cost in materials.items():
            st.write(f"**{item}:** PKR {cost:,.0f}")
        st.progress(min(int((construction_cost / total_project_budget) * 100), 100), text="Construction Share in Total Investment")
