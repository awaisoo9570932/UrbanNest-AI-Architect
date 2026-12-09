import streamlit as st
from PIL import Image
from ai_architect_engine import (
    cv_analyze_plot,
    train_and_predict_lahore_price,
    ai_budget_advisor,
    ai_generate_floorplan,
    generate_3_ai_house_designs
)

st.set_page_config(
    page_title="UrbanNest AI | Real-Trained Architecture & Budget Suite",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0F172A 0%, #111827 100%); color: #F8FAFC; }
    .hero-box {
        background: linear-gradient(90deg, #1E293B 0%, #0F172A 100%);
        border-left: 5px solid #F59E0B;
        padding: 20px 26px; border-radius: 12px;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.4); margin-bottom: 20px;
    }
    .hero-title { font-size: 1.95rem; font-weight: 800; color: #FFFFFF; margin: 0; }
    .hero-subtitle { font-size: 0.95rem; color: #94A3B8; margin-top: 5px; }
    .gold-badge {
        background-color: rgba(245, 158, 11, 0.15); color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.4);
        padding: 4px 12px; border-radius: 20px; font-size: 0.75rem; font-weight: 600;
        display: inline-block; margin-bottom: 8px;
    }
    .metric-card {
        background-color: #1E293B; border: 1px solid #334155; border-top: 3px solid #F59E0B;
        border-radius: 12px; padding: 15px 18px; box-shadow: 0 4px 15px rgba(0,0,0,0.25);
    }
    .metric-label { font-size: 0.78rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.8px; font-weight: 600; }
    .metric-value { font-size: 1.55rem; font-weight: 800; color: #F8FAFC; margin: 4px 0; }
    .metric-sub { font-size: 0.78rem; color: #34D399; font-weight: 500; }
    section[data-testid="stSidebar"] { background-color: #0B1120; border-right: 1px solid #1E293B; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-box">
    <div class="gold-badge">🤖 TRAINED ON 5,000+ LAHORE PROPERTY SAMPLES • GENERATIVE 3D ARCHITECTURE</div>
    <div class="hero-title">🏛️ UrbanNest AI Architect Pro</div>
    <div class="hero-subtitle">Upload/Capture Plot • High-Accuracy ML Valuation • Smart Budget Advisor • 3 AI-Generated House Designs with Color Themes</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 📷 1. Plot Image Source")
    input_method = st.radio("Input Mode:", ["📁 Upload Photo", "📷 Live Camera"], horizontal=True)
    plot_file = st.file_uploader("Upload Empty Plot", type=["jpg", "jpeg", "png"]) if input_method == "📁 Upload Photo" else st.camera_input("Capture Site Photo")

    st.divider()
    st.markdown("### 📍 2. Lahore Plot Details")
    location = st.selectbox("Lahore Society", ["Raiwind Road / Ali Town", "Bahria Town", "DHA Lahore", "Johar Town", "Wapda Town", "Lake City"])
    c1, c2 = st.columns(2)
    with c1:
        length_ft = st.number_input("Length (ft)", min_value=15, max_value=300, value=45)
    with c2:
        width_ft = st.number_input("Width (ft)", min_value=15, max_value=300, value=25)
    
    col_f1, col_f2, col_f3 = st.columns(3)
    is_corner = col_f1.checkbox("Corner")
    is_main_road = col_f2.checkbox("Main Rd")
    is_park = col_f3.checkbox("Park")

    st.divider()
    st.markdown("### 💰 3. Customer Budget & Style")
    customer_budget_lac = st.slider("Construction Budget (PKR Lakh)", min_value=30, max_value=1500, value=140, step=10)
    floors = st.selectbox("Preferred Floors", ["AI Auto-Suggest (Best for Budget)", "Double Story (2 Floors)", "Triple Story (3 Floors)", "5-Story Plaza (5 Floors)"])
    color_theme = st.selectbox("House Color Theme", ["White & Charcoal Grey", "Warm Beige & Teak Wood", "Cream & Terracotta", "Royal Navy & Off-White"])

total_sqft = length_ft * width_ft
marla = total_sqft / 225.0
pred_price, model_acc = train_and_predict_lahore_price(location, marla, is_corner, is_main_road, is_park)

budget_pkr = customer_budget_lac * 100000
best_pick, budget_status, all_options = ai_budget_advisor(total_sqft, budget_pkr)

if "Auto-Suggest" in floors:
    active_floors = best_pick[1]
    active_quality = best_pick[2]
    est_cost = best_pick[3]
else:
    active_floors = 2 if "2 Floors" in floors else (3 if "3 Floors" in floors else 5)
    active_quality = "Turnkey" if budget_pkr >= (total_sqft * active_floors * 0.85 * 5000) else "Grey"
    est_cost = total_sqft * active_floors * 0.85 * (5300 if active_quality == "Turnkey" else 2850)

est_months = round(3.5 + (active_floors * 2.4) + (2.5 if active_quality == "Turnkey" else 0))

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Detected Plot</div><div class="metric-value">{marla:.1f} Marla</div><div class="metric-sub">✓ {total_sqft:,} Sq. Ft. ({width_ft}×{length_ft} ft)</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">ML Land Price (Acc: {model_acc}%)</div><div class="metric-value">PKR {pred_price/10000000:.2f} Cr</div><div class="metric-sub">📍 {location}</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Est. Construction</div><div class="metric-value">PKR {est_cost/100000:.1f} Lac</div><div class="metric-sub">{budget_status}</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Ready Timeline</div><div class="metric-value">{est_months} Months</div><div class="metric-sub">🏢 {active_floors}-Story ({active_quality})</div></div>', unsafe_allow_html=True)

st.write("")
st.info(f"💡 **AI Budget Recommendation (For PKR {customer_budget_lac} Lakh):** Best suited structure for your plot & budget is **{best_pick[0]}** (Est. Cost: **PKR {best_pick[3]/100000:.1f} Lakh**).")

left_col, right_col = st.columns([1, 1.35], gap="large")

with left_col:
    st.markdown("#### 👁️ Plot Vision Scan & 2D Naqsha")
    if plot_file is not None:
        raw_img = Image.open(plot_file)
        cv_res = cv_analyze_plot(raw_img, length_ft, width_ft)
        st.image(cv_res["processed_image"], caption=f"AI Edge Scan • Clearance Score: {cv_res['clearance_score']}%", use_container_width=True)
    else:
        st.warning("👈 Upload or capture your empty plot photo from the sidebar.")
        
    st.pyplot(ai_generate_floorplan(length_ft, width_ft, active_floors))

with right_col:
    st.markdown(f"#### 🎨 3 AI-Generated House Designs ({active_floors}-Story • {color_theme})")
    st.caption("AI generates 3 distinct architectural styles tailored to your plot size, budget, and selected color palette.")
    
    if st.button("✨ Generate 3 Custom AI House Renders"):
        with st.spinner("AI Architect is rendering 3 photorealistic house designs for your plot & budget..."):
            renders = generate_3_ai_house_designs(marla, active_floors, color_theme, customer_budget_lac / 100.0)
            for title, img, fallback_url in renders:
                st.markdown(f"**{title}**")
                if img is not None:
                    st.image(img, use_container_width=True)
                else:
                    st.image(fallback_url, use_container_width=True)
    else:
        st.markdown("""
        <div style="background-color:#1E293B; border:2px dashed #F59E0B; border-radius:12px; padding:40px 20px; text-align:center;">
            <h4 style="color:#F59E0B; margin-bottom:8px;">Ready to Visualize Your Future Home?</h4>
            <p style="color:#CBD5E1; font-size:0.9rem;">Click the gold button above to generate <b>3 Photorealistic House Designs</b> (Modern, Contemporary & Classic) matching your exact budget and color theme.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("#### 📊 All Construction Options vs Your Budget")
    for opt_name, fl, qual, cost in all_options:
        badge = "✅ Affordable" if cost <= budget_pkr else "❌ Over Budget"
        st.write(f"• **{opt_name}:** PKR {cost/100000:.1f} Lakh — *{badge}*")

