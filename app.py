import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="AquaVision AI",
    page_icon="🐠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

:root {
    --deep:   #020d18;
    --card:   #06192a;
    --border: #0d2540;
    --accent: #00c8ff;
    --accent2:#00ffc8;
    --warn:   #ffb347;
    --danger: #ff6b6b;
    --text:   #cde4f5;
    --muted:  #3d5f7e;
    --radius: 14px;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--deep) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif;
    background-image:
        radial-gradient(ellipse at 15% 10%, rgba(0,100,180,0.18) 0%, transparent 55%),
        radial-gradient(ellipse at 85% 85%, rgba(0,180,140,0.12) 0%, transparent 55%),
        radial-gradient(ellipse at 50% 50%, rgba(0,60,120,0.10) 0%, transparent 70%),
        repeating-linear-gradient(
            180deg,
            transparent,
            transparent 80px,
            rgba(0,150,200,0.015) 80px,
            rgba(0,150,200,0.015) 81px
        ) !important;
    background-attachment: fixed !important;
}

/* Subtle animated ocean shimmer overlay */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background:
        radial-gradient(ellipse at 30% 60%, rgba(0,80,160,0.08) 0%, transparent 50%),
        radial-gradient(ellipse at 70% 20%, rgba(0,200,180,0.06) 0%, transparent 45%);
    animation: oceanDrift 18s ease-in-out infinite alternate;
}

@keyframes oceanDrift {
    0%   { opacity: 0.6; transform: scale(1) translateY(0px); }
    50%  { opacity: 1;   transform: scale(1.03) translateY(-8px); }
    100% { opacity: 0.7; transform: scale(1) translateY(4px); }
}

[data-testid="stHeader"]  { background: transparent !important; }
[data-testid="stToolbar"] { display: none; }
section.main > div        { padding-top: 1rem !important; position: relative; z-index: 1; }
#MainMenu, footer         { visibility: hidden; }
h1,h2,h3,h4 { font-family: 'Syne', sans-serif !important; }

[data-testid="stFileUploader"] {
    background: var(--card) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 0.5rem 1rem !important;
}
[data-testid="stFileUploader"]:hover { border-color: var(--accent) !important; }

[data-testid="stMetric"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.25rem !important;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 0.78rem !important; }
[data-testid="stMetricValue"] { color: var(--accent) !important; font-family: 'Syne', sans-serif !important; }
[data-testid="stMetricDelta"] { font-size: 0.8rem !important; }

[data-testid="stExpander"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}
[data-testid="stExpander"] summary { color: var(--text) !important; }

[data-testid="stTabs"] button {
    font-family: 'Syne', sans-serif !important;
    color: var(--muted) !important;
    border-radius: 8px 8px 0 0 !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}
[data-testid="stAlert"] { border-radius: var(--radius) !important; }

::-webkit-scrollbar       { width: 6px; }
::-webkit-scrollbar-track { background: var(--deep); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 99px; }
hr { border-color: var(--border) !important; margin: 1.8rem 0 !important; }

@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position:  200% center; }
}
.shimmer-text {
    background: linear-gradient(90deg, #00c8ff, #00ffc8, #b478ff, #00c8ff);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmer 4s linear infinite;
}
@keyframes floatBubble {
    0%,100% { transform: translateY(0); opacity: .45; }
    50%      { transform: translateY(-16px); opacity: .8; }
}
.bubble   { display:inline-block; animation: floatBubble 3.5s ease-in-out infinite; }
.bubble:nth-child(2) { animation-delay:.5s; }
.bubble:nth-child(3) { animation-delay:1.1s; }

/* Caustic light effect on cards */
@keyframes caustic {
    0%,100% { opacity: 0.03; transform: skewX(0deg) scale(1); }
    50%      { opacity: 0.07; transform: skewX(1deg) scale(1.02); }
}
.caustic-overlay {
    position: absolute;
    inset: 0;
    border-radius: inherit;
    pointer-events: none;
    background: repeating-linear-gradient(
        45deg,
        transparent,
        transparent 12px,
        rgba(0,200,255,0.04) 12px,
        rgba(0,200,255,0.04) 13px
    );
    animation: caustic 6s ease-in-out infinite;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  UNET ARCHITECTURE
# ─────────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.ReLU()
        )
    def forward(self, x): return self.block(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(3, 64);    self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256); self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(256, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, 2); self.dec3 = ConvBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2); self.dec2 = ConvBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128,  64, 2, 2); self.dec1 = ConvBlock(128, 64)
        self.final = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2))
        b  = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.final(d1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource(show_spinner=False)
def load_models():
    unet = UNet().to(device)
    unet.load_state_dict(torch.load("models/best_unet_model.pth", map_location=device))
    unet.eval()
    yolo = YOLO(r"C:\Users\Midhunraj N P\Documents\Underwater_AI_Project\notebooks\runs\detect\train3\weights\best.pt")
    return unet, yolo

transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])


# ─────────────────────────────────────────
#  STATIC SPECIES DATABASE
# ─────────────────────────────────────────
SPECIES_DB = {
    "holothurian": {
        "name": "Holothurian (Sea Cucumber)", "emoji": "🥒",
        "scientific_name": "Holothuroidea",
        "conservation_status": "Data Deficient",
        "one_liner": "A soft-bodied marine animal that slowly crawls the ocean floor, recycling nutrients as it goes.",
        "fun_fact": "When threatened, sea cucumbers can eject their internal organs at predators — and then fully regrow them within weeks.",
        "key_facts": [
            "Prized culinary delicacy across East and Southeast Asia",
            "Bioactive compounds studied for anti-cancer & anti-inflammatory properties",
            "Acts as the ocean's vacuum cleaner — recycles seafloor nutrients",
        ],
    },
    "echinus": {
        "name": "Echinus (Sea Urchin)", "emoji": "🦔",
        "scientific_name": "Echinoidea",
        "conservation_status": "Least Concern",
        "one_liner": "A spiny, globe-shaped grazer that keeps algae in check across rocky reefs worldwide.",
        "fun_fact": "A sea urchin's mouth, called Aristotle's Lantern, has 5 self-sharpening teeth and can chew through solid rock.",
        "key_facts": [
            "Sea urchin embryos are a cornerstone of developmental biology research",
            "Keystone species — controls algae growth that would otherwise smother coral",
            "Golden roe (uni) is a luxury ingredient in Japanese cuisine worldwide",
        ],
    },
    "scallop": {
        "name": "Scallop", "emoji": "🐚",
        "scientific_name": "Pectinidae",
        "conservation_status": "Least Concern",
        "one_liner": "A fast-swimming bivalve with dozens of tiny blue eyes lining its beautiful fan-shaped shell.",
        "fun_fact": "Scallops can swim by rapidly clapping their shells together — jetting away from predators like starfish at surprising speed.",
        "key_facts": [
            "One of the most commercially valuable shellfish globally",
            "Larvae and adductor muscles studied in marine biology & biophysics",
            "Widely farmed in suspended rope systems — China is world's top producer",
        ],
    },
    "starfish": {
        "name": "Starfish (Sea Star)", "emoji": "⭐",
        "scientific_name": "Asteroidea",
        "conservation_status": "Least Concern",
        "one_liner": "A radially symmetric marine predator famed for its remarkable ability to regenerate lost limbs.",
        "fun_fact": "Starfish have no blood — they pump seawater through their bodies using a hydraulic system called the water vascular system.",
        "key_facts": [
            "Regenerative biology actively studied for insights into human tissue repair",
            "Keystone predator — removal causes ecological collapse in reef ecosystems",
            "Iconic attraction for divers and snorkellers supporting marine tourism",
        ],
    },
}

CARD_PALETTE = [
    {"bg":"rgba(0,200,255,0.06)",   "border":"rgba(0,200,255,0.22)",   "accent":"#00c8ff", "glow":"rgba(0,200,255,0.15)"},
    {"bg":"rgba(0,255,200,0.06)",   "border":"rgba(0,255,200,0.22)",   "accent":"#00ffc8", "glow":"rgba(0,255,200,0.15)"},
    {"bg":"rgba(255,179,71,0.06)",  "border":"rgba(255,179,71,0.22)",  "accent":"#ffb347", "glow":"rgba(255,179,71,0.15)"},
    {"bg":"rgba(180,120,255,0.06)", "border":"rgba(180,120,255,0.22)", "accent":"#b478ff", "glow":"rgba(180,120,255,0.15)"},
]

CONS_COLORS = {
    "Least Concern":"#00ffc8", "Near Threatened":"#a8e063",
    "Vulnerable":"#ffb347", "Endangered":"#ff6b6b",
    "Critically Endangered":"#ff4444", "Data Deficient":"#5b7fa3",
}

DEPTH_LABELS = ["Surface Zone","Sunlight Zone","Twilight Zone","Midnight Zone","Abyssal Zone"]


def lookup_species(name: str):
    key = name.strip().lower()
    if key in SPECIES_DB:
        return SPECIES_DB[key]
    for db_key in SPECIES_DB:
        if db_key in key or key in db_key:
            return SPECIES_DB[db_key]
    return None


def render_species_cards(all_species: set):
    for idx, sname in enumerate(sorted(all_species)):
        sp  = lookup_species(sname)
        pal = CARD_PALETTE[idx % len(CARD_PALETTE)]

        if sp is None:
            st.markdown(f"""
            <div style="background:rgba(91,127,163,0.07);border:1px solid #0e2540;
              border-left:4px solid #3d5f7e;border-radius:14px;
              padding:1.2rem 1.5rem;margin-bottom:1.2rem;">
              <p style="color:#3d5f7e;font-family:'Syne',sans-serif;font-weight:700;
                font-size:0.9rem;margin:0 0 0.3rem;">🐾 {sname}</p>
              <p style="color:#2d4a66;font-size:0.82rem;margin:0;">
                Species not in local database.</p>
            </div>""", unsafe_allow_html=True)
            continue

        cons_color  = CONS_COLORS.get(sp["conservation_status"], "#5b7fa3")
        depth_label = DEPTH_LABELS[idx % len(DEPTH_LABELS)]

        # Build key facts as plain HTML list items — no nested markdown issues
        facts_html = ""
        for fact in sp.get("key_facts", []):
            facts_html += f"""
            <li style="color:#9bbdd8;font-size:0.87rem;margin-bottom:0.45rem;
              line-height:1.6;list-style:none;padding-left:0;">
              <span style="color:{pal['accent']};margin-right:0.55rem;font-size:0.7rem;">◆</span>{fact}
            </li>"""

        st.markdown(f"""
        <div style="background:{pal['bg']};border:1px solid {pal['border']};
          border-left:4px solid {pal['accent']};border-radius:18px;
          padding:1.6rem 1.8rem 1.4rem;margin-bottom:1.6rem;
          box-shadow:0 4px 32px {pal['glow']},inset 0 1px 0 rgba(255,255,255,0.04);
          position:relative;overflow:hidden;">

          <div style="position:absolute;top:-40px;right:-40px;width:160px;height:160px;
            background:radial-gradient(circle,{pal['glow']} 0%,transparent 70%);
            border-radius:50%;pointer-events:none;"></div>

          <!-- Header -->
          <div style="display:flex;align-items:flex-start;justify-content:space-between;
            flex-wrap:wrap;gap:0.6rem;margin-bottom:1.1rem;">
            <div style="display:flex;align-items:center;gap:0.7rem;">
              <span style="font-size:2.4rem;line-height:1;
                filter:drop-shadow(0 0 8px {pal['accent']}66);">{sp['emoji']}</span>
              <div>
                <div style="font-family:'Syne',sans-serif;font-size:1.3rem;
                  font-weight:800;color:{pal['accent']};line-height:1.1;
                  text-shadow:0 0 16px {pal['accent']}44;">{sp['name']}</div>
                <div style="color:#3d607e;font-size:0.78rem;font-style:italic;
                  margin-top:0.12rem;">{sp['scientific_name']}</div>
              </div>
            </div>
            <div style="display:flex;flex-direction:column;align-items:flex-end;gap:0.35rem;">
              <span style="background:{cons_color}18;color:{cons_color};
                border:1px solid {cons_color}44;border-radius:99px;
                padding:0.2rem 0.85rem;font-size:0.7rem;
                font-family:'Syne',sans-serif;font-weight:700;white-space:nowrap;">
                ⬤ &nbsp;{sp['conservation_status']}
              </span>
              <span style="background:rgba(255,255,255,0.03);color:#2d4a66;
                border:1px solid #0e2540;border-radius:99px;
                padding:0.15rem 0.7rem;font-size:0.65rem;
                font-family:'Syne',sans-serif;white-space:nowrap;">
                🌊 {depth_label}
              </span>
            </div>
          </div>

          <!-- One-liner -->
          <div style="background:rgba(0,0,0,0.2);border-left:3px solid {pal['accent']}88;
            border-radius:0 8px 8px 0;padding:0.7rem 1rem;margin-bottom:1.3rem;">
            <p style="color:#c4dff2;font-size:0.92rem;margin:0;
              line-height:1.6;font-style:italic;">{sp['one_liner']}</p>
          </div>

          <!-- Key Facts -->
          <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.8rem;">
            <div style="height:1px;flex:1;background:linear-gradient(90deg,{pal['accent']}44,transparent);"></div>
            <p style="font-family:'Syne',sans-serif;font-size:0.67rem;
              letter-spacing:0.14em;color:{pal['accent']};text-transform:uppercase;margin:0;">
              🔬 &nbsp;Key Facts</p>
            <div style="height:1px;flex:1;background:linear-gradient(90deg,transparent,{pal['accent']}44);"></div>
          </div>
          <ul style="margin:0 0 1rem 0;padding:0;">{facts_html}</ul>

          <!-- Fun Fact -->
          <div style="background:linear-gradient(135deg,rgba(0,0,0,0.25),rgba(0,0,0,0.1));
            border:1px solid {pal['border']};border-radius:12px;
            padding:0.9rem 1.1rem;margin-top:0.3rem;position:relative;">
            <div style="position:absolute;top:-1px;left:1rem;right:1rem;height:1px;
              background:linear-gradient(90deg,transparent,{pal['accent']}55,transparent);"></div>
            <p style="font-family:'Syne',sans-serif;font-size:0.65rem;letter-spacing:0.12em;
              color:{pal['accent']}88;text-transform:uppercase;margin:0 0 0.35rem;">
              💡 &nbsp;Deep Sea Fact</p>
            <p style="color:#8ab5d4;font-size:0.85rem;margin:0;line-height:1.55;">
              {sp['fun_fact']}</p>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────
#  HERO HEADER
# ─────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(135deg,#040f1e 0%,#020a14 55%,#051523 100%);
  border:1px solid #0e2540;border-radius:20px;
  padding:2.6rem 3rem 2.2rem;margin-bottom:2rem;position:relative;overflow:hidden;">
  <div style="position:absolute;top:-80px;right:-60px;width:320px;height:320px;
    background:radial-gradient(circle,rgba(0,200,255,0.09) 0%,transparent 68%);
    border-radius:50%;pointer-events:none;"></div>
  <div style="position:absolute;bottom:-60px;left:20px;width:220px;height:220px;
    background:radial-gradient(circle,rgba(0,255,200,0.07) 0%,transparent 68%);
    border-radius:50%;pointer-events:none;"></div>
  <!-- Caustic light lines -->
  <div style="position:absolute;inset:0;pointer-events:none;border-radius:20px;
    background:repeating-linear-gradient(
      -55deg,transparent,transparent 30px,
      rgba(0,180,255,0.025) 30px,rgba(0,180,255,0.025) 31px
    );"></div>
  <div style="position:absolute;right:3.5rem;bottom:1.5rem;display:flex;gap:0.6rem;
    align-items:flex-end;opacity:0.35;">
    <span class="bubble" style="font-size:0.6rem;color:#00c8ff;">●</span>
    <span class="bubble" style="font-size:0.9rem;color:#00ffc8;">●</span>
    <span class="bubble" style="font-size:0.45rem;color:#b478ff;">●</span>
  </div>
  <div style="display:flex;align-items:center;gap:1rem;margin-bottom:0.5rem;">
    <span style="font-size:2.6rem;filter:drop-shadow(0 0 12px rgba(0,200,255,0.5));">🐠</span>
    <h1 class="shimmer-text" style="font-family:'Syne',sans-serif;font-size:2.3rem;
      font-weight:800;margin:0;line-height:1.1;">AquaVision AI</h1>
  </div>
  <p style="color:#3d5f7e;font-size:0.98rem;margin:0 0 1.5rem;
    font-family:'DM Sans',sans-serif;font-weight:300;max-width:620px;">
    Underwater image enhancement with U-Net deep learning, paired with YOLOv8 real-time
    object detection — plus species intelligence for every detected organism.
  </p>
  <div style="display:flex;gap:0.6rem;flex-wrap:wrap;">
    <span style="background:rgba(0,200,255,0.08);color:#00c8ff;border:1px solid rgba(0,200,255,0.22);
      border-radius:99px;padding:0.28rem 0.9rem;font-size:0.73rem;
      font-family:'Syne',sans-serif;font-weight:700;">⬡ U-Net Enhancement</span>
    <span style="background:rgba(0,255,200,0.08);color:#00ffc8;border:1px solid rgba(0,255,200,0.22);
      border-radius:99px;padding:0.28rem 0.9rem;font-size:0.73rem;
      font-family:'Syne',sans-serif;font-weight:700;">⬡ YOLOv8 Detection</span>
    <span style="background:rgba(180,120,255,0.08);color:#b478ff;border:1px solid rgba(180,120,255,0.22);
      border-radius:99px;padding:0.28rem 0.9rem;font-size:0.73rem;
      font-family:'Syne',sans-serif;font-weight:700;">⬡ Species Intelligence</span>
    <span style="background:rgba(255,179,71,0.08);color:#ffb347;border:1px solid rgba(255,179,71,0.22);
      border-radius:99px;padding:0.28rem 0.9rem;font-size:0.73rem;
      font-family:'Syne',sans-serif;font-weight:700;">⬡ Before / After Analysis</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  UPLOAD
# ─────────────────────────────────────────
st.markdown("""<p style="font-family:'Syne',sans-serif;font-size:0.7rem;
  letter-spacing:0.14em;color:#00c8ff;text-transform:uppercase;
  margin-bottom:0.5rem;">📂 &nbsp;Upload Image</p>""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Drop a JPG or PNG underwater image here",
    type=["jpg","jpeg","png"], label_visibility="collapsed",
)

if not uploaded_file:
    st.markdown("""
    <div style="background:#06192a;border:1.5px dashed #0e2540;border-radius:16px;
      padding:3rem;text-align:center;margin-top:0.5rem;
      background-image:radial-gradient(ellipse at center,rgba(0,100,180,0.08) 0%,transparent 70%);">
      <div style="font-size:2rem;margin-bottom:0.5rem;
        filter:drop-shadow(0 0 10px rgba(0,200,255,0.3));">🌊</div>
      <p style="color:#2d4a66;font-size:1rem;margin:0;">
        Awaiting image upload — drag &amp; drop or use the button above</p>
    </div>""", unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────
#  PROCESS
# ─────────────────────────────────────────
with st.spinner("🔬 Loading AI models…"):
    model_unet, yolo_model = load_models()

image = Image.open(uploaded_file).convert("RGB")

with st.spinner("🌊 Enhancing image and running detection…"):
    raw_np      = np.ascontiguousarray(np.array(image))
    raw_results = yolo_model.predict(source=raw_np)
    raw_output  = raw_results[0].plot()
    raw_count   = len(raw_results[0].boxes)

    inp = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        enh = model_unet(inp)
    enhanced_img = np.ascontiguousarray(
        (enh.squeeze().cpu().permute(1,2,0).numpy() * 255).astype("uint8")
    )
    enhanced_results = yolo_model.predict(source=enhanced_img)
    enhanced_output  = enhanced_results[0].plot()
    enhanced_count   = len(enhanced_results[0].boxes)

st.success("✅ Processing complete!", icon="✅")
st.markdown("<hr>", unsafe_allow_html=True)


def get_unique_species(results, model):
    names = set()
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        names.add(model.names[cls_id] if hasattr(model,"names") else str(cls_id))
    return names

all_species = (get_unique_species(raw_results, yolo_model) |
               get_unique_species(enhanced_results, yolo_model))


# ─────────────────────────────────────────
#  METRICS
# ─────────────────────────────────────────
delta_count = enhanced_count - raw_count
delta_label = f"+{delta_count}" if delta_count >= 0 else str(delta_count)

st.markdown("""<p style="font-family:'Syne',sans-serif;font-size:0.7rem;
  letter-spacing:0.14em;color:#00ffc8;text-transform:uppercase;
  margin-bottom:0.6rem;">📊 &nbsp;Detection Summary</p>""", unsafe_allow_html=True)

m1,m2,m3,m4 = st.columns(4)
with m1: st.metric("Raw Detections", raw_count)
with m2: st.metric("Enhanced Detections", enhanced_count, delta=delta_label)
with m3:
    pct = round((delta_count/raw_count*100),1) if raw_count else 0
    st.metric("Detection Change", f"{'+' if pct>=0 else ''}{pct}%")
with m4: st.metric("Unique Species", len(all_species))

st.markdown("<hr>", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────
tab_compare, tab_images, tab_detection, tab_species = st.tabs([
    "⚖️  Before vs After", "🖼️  All Images",
    "🔍  Detection Details", "🌊  Species Intelligence",
])


# ══════════════════════════════════════════
#  TAB 1 — BEFORE VS AFTER
# ══════════════════════════════════════════
with tab_compare:
    st.markdown('<p style="color:#3d5f7e;font-size:0.9rem;margin-bottom:1.2rem;">Side-by-side visual comparison of the original vs enhanced image and detection results.</p>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        st.markdown('<p style="font-family:Syne,sans-serif;font-size:0.7rem;letter-spacing:0.1em;color:#3d5f7e;text-transform:uppercase;margin-bottom:0.4rem;">🔵 Original</p>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
    with col_b:
        st.markdown('<p style="font-family:Syne,sans-serif;font-size:0.7rem;letter-spacing:0.1em;color:#00ffc8;text-transform:uppercase;margin-bottom:0.4rem;">✨ Enhanced</p>', unsafe_allow_html=True)
        st.image(enhanced_img, use_container_width=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    col_c, col_d = st.columns(2, gap="medium")
    with col_c:
        st.markdown('<p style="font-family:Syne,sans-serif;font-size:0.7rem;letter-spacing:0.1em;color:#3d5f7e;text-transform:uppercase;margin-bottom:0.4rem;">🔵 Raw Detection</p>', unsafe_allow_html=True)
        st.image(raw_output, use_container_width=True)
        st.markdown(f'<div style="background:rgba(91,127,163,0.1);border:1px solid #0e2540;border-radius:10px;padding:0.6rem 1rem;text-align:center;margin-top:0.4rem;"><span style="font-family:Syne,sans-serif;font-size:1.3rem;font-weight:700;color:#cde4f5;">{raw_count}</span><span style="color:#3d5f7e;font-size:0.8rem;"> objects</span></div>', unsafe_allow_html=True)
    with col_d:
        st.markdown('<p style="font-family:Syne,sans-serif;font-size:0.7rem;letter-spacing:0.1em;color:#00ffc8;text-transform:uppercase;margin-bottom:0.4rem;">✨ Enhanced Detection</p>', unsafe_allow_html=True)
        st.image(enhanced_output, use_container_width=True)
        st.markdown(f'<div style="background:rgba(0,255,200,0.07);border:1px solid rgba(0,255,200,0.2);border-radius:10px;padding:0.6rem 1rem;text-align:center;margin-top:0.4rem;"><span style="font-family:Syne,sans-serif;font-size:1.3rem;font-weight:700;color:#00ffc8;">{enhanced_count}</span><span style="color:#3d5f7e;font-size:0.8rem;"> objects</span></div>', unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    if enhanced_count > raw_count:
        vbg,vbord,vcol,vicon = "rgba(0,255,200,0.07)","rgba(0,255,200,0.28)","#00ffc8","✅"
        vtxt = f"Enhancement improved detection — <strong>{delta_count} more object{'s' if abs(delta_count)!=1 else ''}</strong> found."
    elif enhanced_count == raw_count:
        vbg,vbord,vcol,vicon = "rgba(0,200,255,0.07)","rgba(0,200,255,0.28)","#00c8ff","ℹ️"
        vtxt = "No significant change in detection count after enhancement."
    else:
        vbg,vbord,vcol,vicon = "rgba(255,107,107,0.07)","rgba(255,107,107,0.28)","#ff6b6b","⚠️"
        vtxt = f"Enhancement reduced detection by <strong>{abs(delta_count)} object{'s' if abs(delta_count)!=1 else ''}</strong>."

    st.markdown(f'<div style="background:{vbg};border:1px solid {vbord};border-left:4px solid {vcol};border-radius:12px;padding:1rem 1.4rem;font-size:0.95rem;color:{vcol};">{vicon} &nbsp;{vtxt}</div>', unsafe_allow_html=True)

    if enhanced_count > 5:
        st.markdown(f'<div style="background:rgba(255,179,71,0.07);border:1px solid rgba(255,179,71,0.28);border-left:4px solid #ffb347;border-radius:12px;padding:1rem 1.4rem;font-size:0.9rem;color:#ffb347;margin-top:0.8rem;">⚠️ &nbsp;<strong>High object density</strong> — {enhanced_count} objects found in enhanced image.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════
#  TAB 2 — ALL IMAGES
# ══════════════════════════════════════════
with tab_images:
    st.markdown('<p style="color:#3d5f7e;font-size:0.9rem;margin-bottom:1.2rem;">Full-resolution view of all four pipeline outputs.</p>', unsafe_allow_html=True)
    g1,g2 = st.columns(2, gap="medium")
    with g1:
        with st.container(border=True):
            st.markdown("**🔵 Original Image**")
            st.image(image, use_container_width=True)
    with g2:
        with st.container(border=True):
            st.markdown("**🔵 Raw YOLO Detection**")
            st.image(raw_output, use_container_width=True)
    g3,g4 = st.columns(2, gap="medium")
    with g3:
        with st.container(border=True):
            st.markdown("**✨ U-Net Enhanced Image**")
            st.image(enhanced_img, use_container_width=True)
    with g4:
        with st.container(border=True):
            st.markdown("**✨ Enhanced YOLO Detection**")
            st.image(enhanced_output, use_container_width=True)


# ══════════════════════════════════════════
#  TAB 3 — DETECTION DETAILS
# ══════════════════════════════════════════
with tab_detection:
    st.markdown('<p style="color:#3d5f7e;font-size:0.9rem;margin-bottom:1.2rem;">Detailed breakdown of YOLO detection results for both pipeline stages.</p>', unsafe_allow_html=True)

    def count_classes(results, model):
        counts = {}
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            n = model.names[cls_id] if hasattr(model,"names") else str(cls_id)
            counts[n] = counts.get(n,0) + 1
        return counts

    raw_cls = count_classes(raw_results, yolo_model)
    enh_cls = count_classes(enhanced_results, yolo_model)
    all_cls = sorted(set(raw_cls)|set(enh_cls))

    with st.expander("📋 Raw Detection — Bounding Box Data", expanded=False):
        if raw_count > 0:
            for i,box in enumerate(raw_results[0].boxes):
                cls_id = int(box.cls[0])
                cn = yolo_model.names[cls_id] if hasattr(yolo_model,"names") else str(cls_id)
                cf = float(box.conf[0]); xy = box.xyxy[0].tolist()
                st.markdown(f'<div style="background:#071828;border:1px solid #0e2540;border-radius:8px;padding:0.6rem 1rem;margin-bottom:0.4rem;font-size:0.85rem;display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;"><strong style="color:#cde4f5;">#{i+1} {cn}</strong><span style="color:#3d5f7e;">Conf: <strong style="color:#00c8ff;">{cf:.2f}</strong> &nbsp;|&nbsp; Box: [{", ".join(f"{v:.0f}" for v in xy)}]</span></div>', unsafe_allow_html=True)
        else:
            st.info("No objects detected in the raw image.")

    with st.expander("📋 Enhanced Detection — Bounding Box Data", expanded=False):
        if enhanced_count > 0:
            for i,box in enumerate(enhanced_results[0].boxes):
                cls_id = int(box.cls[0])
                cn = yolo_model.names[cls_id] if hasattr(yolo_model,"names") else str(cls_id)
                cf = float(box.conf[0]); xy = box.xyxy[0].tolist()
                st.markdown(f'<div style="background:#071828;border:1px solid rgba(0,255,200,0.18);border-radius:8px;padding:0.6rem 1rem;margin-bottom:0.4rem;font-size:0.85rem;display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;"><strong style="color:#cde4f5;">#{i+1} {cn}</strong><span style="color:#3d5f7e;">Conf: <strong style="color:#00ffc8;">{cf:.2f}</strong> &nbsp;|&nbsp; Box: [{", ".join(f"{v:.0f}" for v in xy)}]</span></div>', unsafe_allow_html=True)
        else:
            st.info("No objects detected in the enhanced image.")

    if all_cls:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<p style="font-family:Syne,sans-serif;font-size:0.7rem;letter-spacing:0.14em;color:#00c8ff;text-transform:uppercase;margin-bottom:0.6rem;">🐟 &nbsp;Class-level Breakdown</p>', unsafe_allow_html=True)
        h1,h2,h3 = st.columns([2,1,1])
        h1.markdown("<small style='color:#3d5f7e;'>CLASS</small>", unsafe_allow_html=True)
        h2.markdown("<small style='color:#3d5f7e;'>RAW</small>", unsafe_allow_html=True)
        h3.markdown("<small style='color:#00ffc8;'>ENHANCED</small>", unsafe_allow_html=True)
        for cls in all_cls:
            c1,c2,c3 = st.columns([2,1,1])
            c1.markdown(f"<span style='color:#cde4f5;'>{cls}</span>", unsafe_allow_html=True)
            c2.markdown(f"<span style='color:#3d5f7e;font-family:Syne;font-weight:600;'>{raw_cls.get(cls,0)}</span>", unsafe_allow_html=True)
            c3.markdown(f"<span style='color:#00ffc8;font-family:Syne;font-weight:600;'>{enh_cls.get(cls,0)}</span>", unsafe_allow_html=True)


# ══════════════════════════════════════════
#  TAB 4 — SPECIES INTELLIGENCE
# ══════════════════════════════════════════
with tab_species:
    st.markdown('<p style="color:#3d5f7e;font-size:0.9rem;margin-bottom:1rem;">Ecological, social, cultural, and economic significance for every organism detected in this image.</p>', unsafe_allow_html=True)

    if not all_species:
        st.markdown("""<div style="background:#06192a;border:1.5px dashed #0e2540;
          border-radius:16px;padding:3rem;text-align:center;">
          <div style="font-size:2rem;margin-bottom:0.5rem;">🔍</div>
          <p style="color:#2d4a66;font-size:1rem;margin:0;">
            No species detected — try uploading an image with visible marine organisms.</p>
        </div>""", unsafe_allow_html=True)
    else:
        pills = "".join([
            f'<span style="background:rgba(0,200,255,0.08);color:#00c8ff;border:1px solid rgba(0,200,255,0.28);border-radius:99px;padding:0.32rem 1rem;font-size:0.78rem;font-family:Syne,sans-serif;font-weight:700;">🐾 {s}</span>'
            for s in sorted(all_species)
        ])
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#06192a,#040f1e);
          border:1px solid #0e2540;border-radius:14px;
          padding:1.1rem 1.3rem;margin-bottom:1.5rem;
          box-shadow:inset 0 1px 0 rgba(0,200,255,0.05);">
          <p style="font-family:Syne,sans-serif;font-size:0.67rem;letter-spacing:0.14em;
            color:#2d4a66;text-transform:uppercase;margin:0 0 0.7rem;">
            🧬 &nbsp;Detected Organisms ({len(all_species)})</p>
          <div style="display:flex;flex-wrap:wrap;gap:0.5rem;">{pills}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div style="display:flex;align-items:center;gap:0.8rem;margin-bottom:1.2rem;">
          <div style="height:1px;flex:1;background:linear-gradient(90deg,transparent,rgba(180,120,255,0.4));"></div>
          <p style="font-family:Syne,sans-serif;font-size:0.67rem;letter-spacing:0.14em;
            color:#b478ff;text-transform:uppercase;margin:0;">🌊 &nbsp;Species Intelligence Cards</p>
          <div style="height:1px;flex:1;background:linear-gradient(90deg,rgba(180,120,255,0.4),transparent);"></div>
        </div>""", unsafe_allow_html=True)

        render_species_cards(all_species)

        st.markdown("""
        <div style="background:rgba(255,255,255,0.015);border:1px solid #0a1e30;
          border-radius:10px;padding:0.8rem 1.1rem;margin-top:1rem;">
          <p style="color:#1e3a52;font-size:0.75rem;margin:0;font-style:italic;">
            ℹ️ Species information is curated for educational / demo purposes.
            Always verify with authoritative marine biology sources for research use.</p>
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;padding-bottom:1.5rem;">
  <div style="font-size:1.1rem;margin-bottom:0.4rem;opacity:0.3;">🐠 🌊 🐙 🦑 🐡</div>
  <div style="color:#1a3352;font-size:0.78rem;font-family:DM Sans,sans-serif;">
    AquaVision AI &nbsp;·&nbsp; U-Net + YOLOv8 + Species Intelligence
    &nbsp;·&nbsp; Final Year Project Demo
  </div>
</div>
""", unsafe_allow_html=True)