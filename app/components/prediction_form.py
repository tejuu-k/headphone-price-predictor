"""Reusable prediction input form component."""

import streamlit as st

BRANDS = [
    "boAt", "Sony", "JBL", "Sennheiser", "Bose", "Beats", "Apple",
    "Skullcandy", "Marshall", "Anker", "Zebronics", "Noise", "PTron",
    "Portronics", "Mivi", "Philips", "Audio-Technica", "HyperX", "Razer",
    "SteelSeries", "Corsair", "Logitech", "OnePlus", "Realme", "Xiaomi",
    "Samsung", "Jabra", "Plantronics", "Beyerdynamic", "AKG", "Focal",
    "Shure", "V-MODA", "1More", "Nothing", "FiiO", "Moondrop", "KZ",
    "Hifiman", "Meze Audio", "Dunu", "Tin HiFi", "Tripowin", "BLON",
    "Campfire", "Audeze", "Other",
]


def render_prediction_form() -> dict:
    """Render all input widgets and return the collected dict on submit."""
    with st.form("prediction_form"):
        st.subheader("Headphone Specifications")

        col1, col2, col3 = st.columns(3)

        with col1:
            brand = st.selectbox("Brand", BRANDS, index=0)
            rating = st.slider("Customer Rating", min_value=1.0, max_value=5.0,
                               value=4.0, step=0.1)
            num_reviews = st.number_input("Number of Reviews", min_value=0,
                                          max_value=200000, value=5000, step=500)
            has_mic = st.checkbox("Has Microphone", value=True)

        with col2:
            connectivity = st.selectbox("Connectivity", ["Bluetooth", "Wired", "Both"])
            form_factor = st.selectbox("Form Factor", ["Over-ear", "On-ear", "In-ear"])
            noise_cancellation = st.selectbox("Noise Cancellation", ["None", "ANC", "ENC"])
            water_resistant = st.checkbox("Water Resistant", value=False)

        with col3:
            battery_hours = st.slider("Battery Life (hours, 0 = wired)",
                                       min_value=0, max_value=120, value=20)
            bt_version = st.selectbox("Bluetooth Version",
                                       [0.0, 4.0, 4.1, 5.0, 5.1, 5.2, 5.3, 5.4],
                                       index=3,
                                       help="Set to 0.0 for wired headphones")
            driver_size_mm = st.slider("Driver Size (mm)", min_value=0, max_value=100, value=40)
            charging_type = st.selectbox("Charging Type",
                                          ["USB-C", "Micro-USB", "3.5mm", "USB-A", "Lightning"])
            warranty_years = st.selectbox("Warranty (years)", [1, 2], index=0)

        submitted = st.form_submit_button("🔮 Predict Price", use_container_width=True)

    if submitted:
        return {
            "brand": brand,
            "rating": rating,
            "num_reviews": num_reviews,
            "has_mic": has_mic,
            "connectivity": connectivity,
            "form_factor": form_factor,
            "noise_cancellation": noise_cancellation,
            "water_resistant": water_resistant,
            "battery_hours": battery_hours,
            "bluetooth_version": bt_version,
            "driver_size_mm": driver_size_mm,
            "charging_type": charging_type,
            "warranty_years": warranty_years,
        }
    return None
