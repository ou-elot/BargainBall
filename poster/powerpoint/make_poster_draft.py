"""Create a method-forward editable poster draft (36 x 24 in, landscape)."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "poster" / "figures"
OUT = ROOT / "poster" / "powerpoint" / "poster_draft.pptx"

NAVY = RGBColor(23, 50, 77)
BLUE = RGBColor(27, 85, 122)
TEAL = RGBColor(22, 141, 136)
ORANGE = RGBColor(232, 121, 61)
PAPER = RGBColor(245, 243, 237)
PALE = RGBColor(232, 241, 245)
WHITE = RGBColor(255, 255, 255)
MUTED = RGBColor(82, 101, 121)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(36), Inches(24)
slide = prs.slides.add_slide(prs.slide_layouts[6])
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = PAPER


def text(x, y, w, h, value, size, color=NAVY, bold=False,
         align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, margin=0.06):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(margin)
    frame.margin_top = frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    para = frame.paragraphs[0]
    para.alignment = align
    para.space_after = Pt(0)
    run = para.add_run()
    run.text = value
    run.font.name = "Aptos"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return shape


def box(x, y, w, h, fill, square=False):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE if square else MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    return shape


def card(x, y, w, h, title, body, color=TEAL, body_size=17):
    box(x, y, w, h, WHITE)
    box(x, y, w, 0.60, color, square=True)
    text(x + 0.25, y + 0.05, w - 0.5, 0.49, title, 21, WHITE, True,
         valign=MSO_ANCHOR.MIDDLE)
    text(x + 0.30, y + 0.77, w - 0.60, h - 0.90, body, body_size)


def chart(x, y, w, h, title, image, caption):
    box(x, y, w, h, WHITE)
    text(x + 0.25, y + 0.10, w - 0.5, 0.48, title, 20, NAVY, True)
    image_path = Path(image) if Path(image).is_absolute() else FIGURES / image
    with Image.open(image_path) as im:
        aspect = im.width / im.height
    area_x, area_y = x + 0.34, y + 0.68
    area_w, area_h = w - 0.68, h - 1.38
    if aspect >= area_w / area_h:
        image_w = area_w
        image_h = image_w / aspect
    else:
        image_h = area_h
        image_w = image_h * aspect
    image_x = area_x + (area_w - image_w) / 2
    image_y = area_y + (area_h - image_h) / 2
    slide.shapes.add_picture(str(image_path), Inches(image_x), Inches(image_y),
                             width=Inches(image_w), height=Inches(image_h))
    text(x + 0.27, y + h - 0.60, w - 0.54, 0.43, caption, 13, MUTED)


def node(x, y, w, title, detail, color=PALE):
    box(x, y, w, 1.42, color)
    text(x + 0.08, y + 0.10, w - 0.16, 0.42, title, 17, NAVY, True,
         PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(x + 0.08, y + 0.57, w - 0.16, 0.72, detail, 13, MUTED,
         align=PP_ALIGN.CENTER)


# Header and concise finding
box(0.65, 0.45, 34.7, 2.55, NAVY)
text(1.15, 0.58, 33.6, 1.02, "More Ball for Your Buck", 60, WHITE, True)
text(1.20, 1.65, 33.2, 0.53,
     "Scouting undervalued NBA players with next-season performance forecasts",
     25, WHITE)
text(1.20, 2.28, 33.2, 0.40,
     "Elliott Ou  |  Stanford University  |  CS230",
     18, RGBColor(205, 222, 231))
box(0.65, 3.18, 34.7, 0.88, PALE)
text(0.95, 3.28, 34.1, 0.66,
     "A shared network forecasts 16 outcomes → PCA summarizes the skill profile → "
     "development profile RMSE: 0.893 vs. 0.971 for persistence",
     20, NAVY, True, valign=MSO_ANCHOR.MIDDLE)

margin, gap = 0.65, 0.42
cw = (36 - 2 * margin - 2 * gap) / 3
x1, x2, x3 = margin, margin + cw + gap, margin + 2 * (cw + gap)

# Column 1: problem, data and the actual architecture
card(x1, 4.38, cw, 3.40, "THE QUESTION",
     "Can a shared model forecast a player’s next-season profile better than "
     "repeating last season—and can forecasts add context to salary?\n\n"
     "Goal: decision support, not an automated contract decision.",
     body_size=18)
card(x1, 7.98, cw, 3.65, "DATA",
     "11,272 consecutive-season player examples · regular seasons 1996–97 to 2025–26\n\n"
     "22 prior-season features: age, minutes, box-score and advanced stats, plus "
     "position indicators\n\n"
     "Random split: 7,890 train / 1,691 development / 1,691 test (seed 42)",
     color=BLUE, body_size=17)

box(x1, 11.83, cw, 8.92, WHITE)
box(x1, 11.83, cw, 0.60, TEAL, square=True)
text(x1 + 0.25, 11.88, cw - 0.5, 0.49,
     "MODEL ARCHITECTURE", 21, WHITE, True, valign=MSO_ANCHOR.MIDDLE)
nx, ny = x1 + 0.25, 12.75
node(nx, ny, 2.25, "22 INPUTS", "scaled season\nfeatures")
text(nx + 2.27, ny + 0.34, 0.48, 0.58, "→", 25, ORANGE, True,
     PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
node(nx + 2.76, ny, 2.12, "64 UNITS", "shared dense\nlayer · ReLU")
text(nx + 4.91, ny + 0.34, 0.48, 0.58, "→", 25, ORANGE, True,
     PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
node(nx + 5.40, ny, 2.05, "32 UNITS", "shared dense\nlayer · ReLU")
text(nx + 7.48, ny + 0.34, 0.48, 0.58, "→", 25, ORANGE, True,
     PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
node(nx + 7.98, ny, 2.58, "16 OUTPUTS", "linear heads:\nnext-season stats")
text(x1 + 0.35, 14.65, cw - 0.7, 5.72,
     "One shared NumPy MLP\n\n"
     "• One hidden representation serves all 16 targets\n"
     "• Masked task-balanced MSE: average each target over observed labels, "
     "then average across targets\n"
     "• L2 regularization · Adam · batch size 64 · He initialization\n"
     "• 10% dropout; development-selected checkpoint at epoch 66\n"
     "• Missing labels are masked, not filled in",
     16, NAVY)

# Column 2: PCA and main result
box(x2, 4.38, cw, 5.10, WHITE)
box(x2, 4.38, cw, 0.60, BLUE, square=True)
text(x2 + 0.25, 4.43, cw - 0.5, 0.49,
     "PCA BUILDS A SKILL-PROFILE SPACE", 20, WHITE, True,
     valign=MSO_ANCHOR.MIDDLE)
py = 5.30
node(x2 + 0.22, py, 2.62, "13 STATS",
     "impact, rates,\nefficiency")
text(x2 + 2.86, py + 0.34, 0.38, 0.58, "→", 24, ORANGE, True,
     PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
node(x2 + 3.24, py, 2.48, "STANDARDIZE",
     "training-set\nmeans & scales")
text(x2 + 5.74, py + 0.34, 0.38, 0.58, "→", 24, ORANGE, True,
     PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
node(x2 + 6.12, py, 1.68, "PCA",
     "fit on\ntraining data")
text(x2 + 7.82, py + 0.34, 0.38, 0.58, "→", 24, ORANGE, True,
     PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
node(x2 + 8.20, py, 2.62, "9 COMPONENTS",
     "retain 96.03%\nof variance", RGBColor(231, 244, 240))
text(x2 + 0.34, 7.10, cw - 0.68, 0.95,
     "The 13 jointly observed impact / skill / efficiency statistics define the "
     "profile; total minutes and salary are excluded. PCA is fit on training "
     "outcomes only, then the same transformation scores forecasts and outcomes.",
     15, NAVY)
# Exact cumulative-variance result; do not invent the unreported component curve.
text(x2 + 0.38, 8.07, cw - 0.76, 0.30,
     "Cumulative variance retained by the 9 selected components",
     13, MUTED, True)
bar_x, bar_y, bar_w, bar_h = x2 + 0.40, 8.42, cw - 0.80, 0.34
box(bar_x, bar_y, bar_w, bar_h, RGBColor(226, 233, 235))
box(bar_x, bar_y, bar_w * 0.9603, bar_h, TEAL, square=True)
text(bar_x, 8.80, bar_w, 0.30,
     "96.03% retained by 9 of 13 components",
     13, NAVY, True, PP_ALIGN.CENTER)

chart(x2, 9.66, cw, 3.85, "PROFILE-SPACE RMSE · DEVELOPMENT",
      "profile_rmse.png",
      "n = 1,689 complete profiles · lower is better · ≈8.1% reduction.")
chart(x2, 13.68, cw, 7.07, "PCA SKILL-PROFILE SPACE · OBSERVED VS. FORECAST",
      ROOT / "results" / "development" / "multitask_profile" /
      "20261126_134225_952836" / "visualizations" /
      "development_pca_profiles.png",
      "Projection onto the first two PCs; full profile error is scored across 9 retained PCs.")

# Column 3: salary analysis, supporting result and appropriately quiet limitation
card(x3, 4.38, cw, 3.20, "FROM FORECASTS TO SALARY",
     "A histogram gradient-boosting model predicts log salary-cap share from "
     "out-of-fold training forecasts and player context. Prior salary is excluded; comparator "
     "is a historical-comp median.",
     color=BLUE, body_size=17)
chart(x3, 7.78, cw, 5.02, "2025 SALARY TEST",
       "salary_test_errors.png",
       "Fit through 2024 · 424 verified test salaries · MAE in cap percentage points.")
card(x3, 13.08, cw, 2.80, "INTERPRETING THE SALARY RESULT",
     "Mean signed error: -0.29 cap points; historical-comp median MAE: 5.09 points.",
     color=TEAL, body_size=18)
card(x3, 16.05, cw, 3.10, "TAKEAWAY",
     "The shared model improves next-season profile forecasts over persistence. "
     "Gradient boosting improves salary estimates on the 2025 test set.",
     color=BLUE, body_size=19)
card(x3, 19.32, cw, 1.43, "EVALUATION NOTE",
     "2026 forecasts are presentation outputs; no accuracy metrics are reported.",
     color=ORANGE, body_size=14)

# Source/technical footer; caveats remain subordinate to the results and methods.
box(0.65, 21.00, 34.7, 1.15, RGBColor(230, 234, 232))
text(0.92, 21.07, 34.15, 0.50,
     "DATA & METHODS  |  Datta (2026); SportsDataverse (2026); salary archives documented "
     "in project report. PCA; shared MLP; He et al. (2015); Kingma & Ba (2015).",
     12, NAVY)
text(0.92, 21.62, 34.15, 0.34,
      "DRAFT FOR REVIEW · 36″ × 24″ landscape · Salary model fit through 2024; evaluated on 2025.",
     12, MUTED)

prs.core_properties.title = "More Ball for Your Buck: Scouting Undervalued NBA Players"
prs.core_properties.subject = "Method-forward editable poster draft"
prs.core_properties.author = "Elliott Ou"
prs.core_properties.keywords = "NBA, forecasting, PCA, shared neural network, poster draft"
OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(OUT)
