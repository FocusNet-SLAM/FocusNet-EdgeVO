import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 9
})

fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
ax.set_xlim(0, 11)
ax.set_ylim(0, 5.2)
ax.axis('off')

# Color palette
c_input = "#34495e"
c_stem = "#2980b9"
c_detail = "#3498db"
c_enc = "#16a085"
c_cbam = "#e67e22"
c_context = "#d35400"
c_dec = "#8e44ad"
c_head = "#27ae60"
c_bg_detail = "#ebf5fb"
c_bg_context = "#e8f8f5"
c_bg_decoder = "#f4ecf7"

# Background grouping boxes
rect_detail = patches.FancyBboxPatch((1.6, 3.2), 3.0, 1.6, boxstyle="round,pad=0.1", 
                                     facecolor=c_bg_detail, edgecolor="#aed6f1", linestyle="--", linewidth=1.2)
ax.add_patch(rect_detail)
ax.text(3.1, 4.65, "High-Resolution Detail Path (Native Spatial Grid)", ha="center", fontsize=9, fontweight="bold", color="#1b4f72")

rect_context = patches.FancyBboxPatch((1.6, 0.4), 5.5, 2.4, boxstyle="round,pad=0.1", 
                                      facecolor=c_bg_context, edgecolor="#a3e4d7", linestyle="--", linewidth=1.2)
ax.add_patch(rect_context)
ax.text(4.35, 2.65, "Downsampled Context Path (Multi-Scale Semantics)", ha="center", fontsize=9, fontweight="bold", color="#0e6251")

rect_decoder = patches.FancyBboxPatch((7.4, 0.4), 2.5, 4.4, boxstyle="round,pad=0.1", 
                                      facecolor=c_bg_decoder, edgecolor="#d2b4de", linestyle="--", linewidth=1.2)
ax.add_patch(rect_decoder)
ax.text(8.65, 4.65, "Lightweight Fusion & Decoder", ha="center", fontsize=9, fontweight="bold", color="#4a235a")

def draw_block(x, y, w, h, title, subtitle, color, text_color="white"):
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", 
                                facecolor=color, edgecolor="#2c3e50", linewidth=1.0)
    ax.add_patch(box)
    ax.text(x + w/2, y + h*0.62, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=text_color)
    ax.text(x + w/2, y + h*0.28, subtitle, ha="center", va="center", fontsize=7.2, color=text_color)

def draw_arrow(x1, y1, x2, y2, color="#2c3e50", style="->", rad=0.0):
    conn = f"arc3,rad={rad}" if rad != 0 else "arc3,rad=0"
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.2, connectionstyle=conn))

# 1. Input
draw_block(0.2, 3.4, 0.9, 0.9, "Input Image", "3 x 240 x 320", c_input)

# 2. Stem
draw_block(1.8, 3.4, 1.1, 0.9, "Conv Stem", "16 x 240 x 320", c_stem)
draw_arrow(1.1, 3.85, 1.8, 3.85)

# 3. Detail Block
draw_block(3.3, 3.4, 1.1, 0.9, "Detail Path", "DWConv (16ch)\n240 x 320", c_detail)
draw_arrow(2.9, 3.85, 3.3, 3.85)

# 4. Context Encoder Path
# Enc 2
draw_block(1.9, 1.6, 1.0, 0.85, "Enc Stage 2", "DW s=2 (32ch)\n120 x 160", c_enc)
draw_arrow(2.35, 3.4, 2.4, 2.45, rad=0.1)

# Enc 3
draw_block(3.2, 1.6, 1.0, 0.85, "Enc Stage 3", "DW s=2 (64ch)\n60 x 80", c_enc)
draw_arrow(2.9, 2.02, 3.2, 2.02)

# Enc 4
draw_block(4.5, 1.6, 1.0, 0.85, "Enc Stage 4", "DW s=2 (96ch)\n30 x 40", c_enc)
draw_arrow(4.2, 2.02, 4.5, 2.02)

# CBAM Attention
draw_block(5.8, 1.6, 1.1, 0.85, "CBAM Block", "Channel + Spatial\n30 x 40 (96ch)", c_cbam)
draw_arrow(5.5, 2.02, 5.8, 2.02)

# Dilated Context Conv
draw_block(5.8, 0.55, 1.1, 0.75, "Dilated Conv", "DW d=2 (96ch)\n30 x 40", c_context)
draw_arrow(6.35, 1.6, 6.35, 1.3)

# 5. Decoder & Skip Connections
# Dec 3
draw_block(7.6, 0.8, 1.1, 0.8, "Dec Stage 3", "Upsample (2x)\n+ Enc3 (64ch)", c_dec)
draw_arrow(6.9, 0.92, 7.6, 1.2) # From dilated context
draw_arrow(3.7, 1.6, 7.6, 1.35, rad=-0.25, color="#16a085") # Skip from Enc 3

# Dec 2
draw_block(7.6, 2.0, 1.1, 0.8, "Dec Stage 2", "Upsample (2x)\n+ Enc2 (32ch)", c_dec)
draw_arrow(8.15, 1.6, 8.15, 2.0)
draw_arrow(2.4, 1.6, 7.6, 2.55, rad=-0.3, color="#16a085") # Skip from Enc 2

# Dec 1
draw_block(7.6, 3.4, 1.1, 0.85, "Dec Stage 1", "Upsample (2x)\n+ Detail (16ch)", c_dec)
draw_arrow(8.15, 2.8, 8.15, 3.4)
draw_arrow(4.4, 3.85, 7.6, 3.85, color="#3498db") # Skip from Detail Path

# 6. Head
draw_block(9.2, 3.4, 1.2, 0.85, "Prediction Head", "1x1 Conv + Sigmoid\n1 x 240 x 320", c_head)
draw_arrow(8.7, 3.85, 9.2, 3.85)

# Output Mask
draw_block(9.2, 2.1, 1.2, 0.9, "Dynamic Mask", "p(u,v) in [0, 1]\nThreshold tau=0.5", "#2c3e50")
draw_arrow(9.8, 3.4, 9.8, 3.0)

# Total Parameters Tag
badge = patches.FancyBboxPatch((0.2, 0.55), 1.2, 0.65, boxstyle="round,pad=0.05", facecolor="#f39c12", edgecolor="#d68910")
ax.add_patch(badge)
ax.text(0.8, 0.98, "Total Complexity", ha="center", fontsize=7.5, fontweight="bold", color="white")
ax.text(0.8, 0.72, "41,779 Params\n167 KB Storage", ha="center", fontsize=7.0, color="white")

# Legend for operations
leg_box = patches.FancyBboxPatch((0.2, 1.5), 1.2, 1.5, boxstyle="round,pad=0.05", facecolor="#ffffff", edgecolor="#bdc3c7")
ax.add_patch(leg_box)
ax.text(0.8, 2.82, "Legend / Operators", ha="center", fontsize=7.5, fontweight="bold", color="#2c3e50")
ax.text(0.3, 2.50, "[*] DWConv Block", fontsize=6.8, color=c_enc)
ax.text(0.3, 2.22, "[*] CBAM Attention", fontsize=6.8, color=c_cbam)
ax.text(0.3, 1.94, "[*] Skip Connection", fontsize=6.8, color="#16a085")
ax.text(0.3, 1.66, "[*] Bilinear Upsample", fontsize=6.8, color=c_dec)

plt.tight_layout()
out_dir = Path(__file__).resolve().parents[1] / "docs"
out_dir.mkdir(parents=True, exist_ok=True)
out_file = out_dir / "focusnet_neural_architecture.png"
plt.savefig(out_file, bbox_inches='tight', dpi=300)
print(f"Generated clean neural architecture diagram at: {out_file}")
