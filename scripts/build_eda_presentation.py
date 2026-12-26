from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# Paths
FIG_DIR = Path(r"C:\Users\tanvi\.gemini\antigravity\brain\0de5cfa6-84d1-4959-8f34-cf8f18b76529\scratch\eda_validation\figures")
OUT_PPTX = Path(r"e:\tanvi\CSE713\presentation\CSE713_EDA_Presentation.pptx")
OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)

# Palette — Clean Academic Navy & Slate
NAVY = RGBColor(0x0F, 0x17, 0x2A)
NAVY_MID = RGBColor(0x1E, 0x29, 0x3B)
SLATE = RGBColor(0x47, 0x55, 0x69)
CANVAS = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
BLUE_SOFT = RGBColor(0xEF, 0xF6, 0xFF)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_SOFT = RGBColor(0xFF, 0xFB, 0xEB)
AMBER_BDR = RGBColor(0xF5, 0x9E, 0x0B)
GREEN = RGBColor(0x04, 0x78, 0x57)
GREEN_SOFT = RGBColor(0xEC, 0xFD, 0xF5)
RED = RGBColor(0xB9, 0x1C, 0x1C)
RED_SOFT = RGBColor(0xFE, 0xF2, 0xF2)
LIGHT_TEXT = RGBColor(0xE2, 0xE8, 0xF0)

FONT = "Calibri"
SLIDE_W = 13.333
SLIDE_H = 7.5

prs = Presentation()
prs.slide_width = Inches(SLIDE_W)
prs.slide_height = Inches(SLIDE_H)
BLANK_LAYOUT = prs.slide_layouts[6]


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color, border_color=None, border_pt=0.75, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.05
    return shp


def add_textbox(slide, left, top, width, height, text="", size=12, bold=False, color=NAVY_MID,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, size=11.5, color=NAVY_MID,
                bullet_char="• ", space_after=5, line_spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if isinstance(item, tuple):
            prefix, body = item
            r0 = p.add_run()
            r0.text = bullet_char + prefix
            r0.font.name = FONT
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = NAVY
            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = False
            r1.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = bullet_char + item
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def add_header(slide, section_kicker, title, context_banner, page_num, total_pages=14):
    set_bg(slide, CANVAS)
    add_rect(slide, 0, 0, SLIDE_W, 0.08, BLUE)
    add_textbox(slide, 0.55, 0.16, 10.5, 0.28, section_kicker.upper(), size=9.5, bold=True, color=BLUE)
    add_textbox(slide, 0.55, 0.40, 11.8, 0.48, title, size=22, bold=True, color=NAVY)
    if context_banner:
        add_rect(slide, 0.55, 0.92, 12.23, 0.50, BLUE_SOFT, border_color=RGBColor(0xBF, 0xDB, 0xFE), border_pt=0.75, rounded=True)
        add_rect(slide, 0.55, 0.92, 0.08, 0.50, BLUE)
        tb = slide.shapes.add_textbox(Inches(0.72), Inches(0.95), Inches(11.95), Inches(0.44))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
        p = tf.paragraphs[0]
        if isinstance(context_banner, tuple):
            r0 = p.add_run()
            r0.text = context_banner[0] + " "
            r0.font.name = FONT
            r0.font.size = Pt(11.3)
            r0.font.bold = True
            r0.font.color.rgb = BLUE
            r1 = p.add_run()
            r1.text = context_banner[1]
            r1.font.name = FONT
            r1.font.size = Pt(11.3)
            r1.font.color.rgb = NAVY_MID
        else:
            r0 = p.add_run()
            r0.text = context_banner
            r0.font.name = FONT
            r0.font.size = Pt(11.3)
            r0.font.color.rgb = NAVY_MID
    add_textbox(slide, 0.55, 7.15, 9.5, 0.28,
                "CSE713: Advanced Syntactic Pattern Recognition  |  Exploratory Data Analysis  |  Group 11 (Tanvir Rahman)",
                size=8.5, color=SLATE)
    add_textbox(slide, 11.6, 7.15, 1.18, 0.28, f"{page_num} / {total_pages}", size=8.5, bold=True, color=SLATE, align=PP_ALIGN.RIGHT)


def add_image_card(slide, img_name, left, top, width, height, caption=None):
    add_rect(slide, left, top, width, height, WHITE, border_color=BORDER, border_pt=0.8, rounded=True)
    img_path = FIG_DIR / img_name
    im = Image.open(img_path)
    iw, ih = im.size
    ar = iw / ih

    pad_x = 0.16
    pad_top = 0.16
    pad_bot = 0.32 if caption else 0.14
    avail_w = width - 2 * pad_x
    avail_h = height - pad_top - pad_bot

    if avail_w / avail_h > ar:
        draw_h = avail_h
        draw_w = draw_h * ar
    else:
        draw_w = avail_w
        draw_h = draw_w / ar

    img_left = left + (width - draw_w) / 2.0
    img_top = top + pad_top + (avail_h - draw_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(img_left), Inches(img_top), Inches(draw_w), Inches(draw_h))

    if caption:
        add_textbox(slide, left + 0.12, top + height - 0.28, width - 0.24, 0.24,
                    caption, size=8.5, color=SLATE, align=PP_ALIGN.CENTER)


def add_card(slide, left, top, width, height, title, items, accent=BLUE, bg=WHITE, title_size=12, body_size=10.8):
    add_rect(slide, left, top, width, height, bg, border_color=BORDER, border_pt=0.75, rounded=True)
    add_rect(slide, left, top, width, 0.06, accent)
    add_textbox(slide, left + 0.12, top + 0.10, width - 0.24, 0.32, title, size=title_size, bold=True, color=NAVY)
    if isinstance(items, str):
        add_textbox(slide, left + 0.12, top + 0.42, width - 0.24, height - 0.48, items, size=body_size, color=NAVY_MID)
    else:
        add_bullets(slide, left + 0.12, top + 0.42, width - 0.24, height - 0.48, items, size=body_size, space_after=4)


def add_table_styled(slide, left, top, width, height, headers, rows, right_align_cols=None, font_size=9.8, col_widths=None):
    right_align_cols = set(right_align_cols or [])
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths is not None:
        total_w = sum(col_widths)
        for c, cw in enumerate(col_widths):
            tbl.columns[c].width = Inches(width * (cw / total_w))

    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if c in right_align_cols else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = str(h)
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows):
        bg = WHITE if r_idx % 2 == 0 else RGBColor(0xF1, 0xF5, 0xF9)
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if c in right_align_cols else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.color.rgb = NAVY_MID
    return tbl_shape


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()


# =============================================================================
# SLIDE 1 — COVER SLIDE
# =============================================================================
s1 = prs.slides.add_slide(BLANK_LAYOUT)
set_bg(s1, NAVY)
add_rect(s1, 0, 0, 0.22, SLIDE_H, BLUE)
add_rect(s1, 0.22, 0, SLIDE_W - 0.22, 0.08, AMBER_BDR)

add_textbox(s1, 0.85, 0.85, 11.5, 0.4,
            "CSE713: ADVANCED SYNTACTIC PATTERN RECOGNITION  •  EXPLORATORY DATA ANALYSIS",
            size=11.5, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))

add_textbox(s1, 0.85, 1.38, 11.6, 1.55,
            "Exploratory Data Analysis:\nDhaka Traffic Images, CCTV & Audio",
            size=40, bold=True, color=WHITE, line_spacing=1.10)

add_textbox(s1, 0.85, 3.10, 11.2, 0.85,
            "Inspecting Bangladeshi road imagery, Dhaka Metropolitan Police (DMP) Closed-Circuit Television (CCTV) footage, and Dhaka street audio prior to training our Probabilistic Context-Free Grammar (PCFG) multi-object tracking pipeline.",
            size=15, color=LIGHT_TEXT, line_spacing=1.25)

pills = [
    ("17,326 Images", "ODS_New road dataset\n81,542 boxes across 17 vehicle classes", BLUE),
    ("5 CCTV Videos", "Dhaka Metropolitan Police (DMP)\n4 cameras, 87.3 min total, 1920x1080", AMBER_BDR),
    ("775 Audio Clips", "NoisySoundBD Dhaka street audio\n+ 240 ESC-50 reference clips", GREEN),
]
for i, (big, sub, acc) in enumerate(pills):
    px = 0.85 + i * 4.02
    add_rect(s1, px, 4.30, 3.72, 1.42, NAVY_MID, border_color=acc, border_pt=1.5, rounded=True)
    add_rect(s1, px, 4.30, 3.72, 0.08, acc)
    add_textbox(s1, px + 0.18, 4.48, 3.36, 0.45, big, size=22, bold=True, color=WHITE)
    add_textbox(s1, px + 0.18, 4.98, 3.36, 0.62, sub, size=11.5, color=LIGHT_TEXT)

add_textbox(s1, 0.85, 6.28, 11.5, 0.72,
            "Presenter: Tanvir Rahman  (ID: 1000065114, Group 11)\nFaculty: Annajiat Rasel   |   Fall 2026",
            size=13, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.3)

add_notes(s1, """This presentation walks through the Exploratory Data Analysis for our CSE713 project.
Before training any detector or tracker, we examined all three data sources — road images, DMP CCTV videos, and Dhaka street audio — to find label errors, class imbalance, camera differences, and potential data leakage.""")


# =============================================================================
# SLIDE 2 — OVERVIEW & DATASETS
# =============================================================================
s2 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s2,
    "01 · Project Overview",
    "Why We Inspect the Data Before Training Models",
    ("Exploratory Data Analysis (EDA):", "Checking raw data for annotation errors, class skew, and domain differences before any model is trained."),
    2
)

cards_s2 = [
    ("1. Road Images (ODS_New)", BLUE, [
        ("Contents: ", "17,326 Bangladeshi road photos with 81,542 labeled boxes across 17 classes (Rickshaw, CNG, Bus, Car, etc.)."),
        ("Purpose: ", "Standard pretrained detectors miss local Dhaka vehicles like Rickshaws, CNGs, and Easybikes."),
        ("Role: ", "Trains and validates our YOLO vehicle detector."),
    ]),
    ("2. CCTV Videos (DMP_Videos)", AMBER_BDR, [
        ("Contents: ", "5 Dhaka Metropolitan Police (DMP) CCTV clips across 4 intersections (87.3 min, 1920x1080)."),
        ("Purpose: ", "Still images cannot show motion or how vehicles vanish behind larger buses."),
        ("Role: ", "Provides real traffic sequences for tracking and grammar-based tracklet stitching."),
    ]),
    ("3. Street Audio (NoisySoundBD)", GREEN, [
        ("Contents: ", "775 Dhaka street recordings (traffic, construction, ambient) plus 240 ESC-50 clips for external checks."),
        ("Purpose: ", "Since DMP CCTV footage lacks live street audio, pairing Dhaka recordings adds an acoustic modality."),
        ("Role: ", "Supplies discrete sound cues alongside visual motion symbols."),
    ]),
]
for i, (t, acc, bullets) in enumerate(cards_s2):
    add_card(s2, 0.55 + i * 4.15, 1.62, 3.92, 3.55, t, bullets, accent=acc, title_size=13, body_size=11)

add_rect(s2, 0.55, 5.42, 12.23, 1.48, AMBER_SOFT, border_color=AMBER_BDR, border_pt=1.0, rounded=True)
add_rect(s2, 0.55, 5.42, 0.10, 1.48, AMBER_BDR)
add_textbox(s2, 0.80, 5.52, 11.8, 0.34, "Problem Statement: Occlusion in Traffic Tracking", size=13, bold=True, color=AMBER)
add_textbox(s2, 0.80, 5.88, 11.8, 0.92,
            "When a Rickshaw or CNG passes behind a Bus in CCTV video, standard trackers often drop its ID and assign a new number when it reappears. "
            "Our approach converts each vehicle's movement (cruise, slow, stop, turn) and acoustic context into symbols, then uses a Probabilistic Context-Free Grammar (PCFG) — structured like grammar rules in a language — to check whether two broken tracklets belong to the same trip and explain the merge with a parse tree.",
            size=11.3, color=NAVY_MID, line_spacing=1.22)

add_notes(s2, """Before building models, we need to understand what is actually inside each dataset.
Here are the three modalities: ODS_New trains the vehicle detector, DMP_Videos is our real Dhaka CCTV tracking setting, and NoisySoundBD adds Dhaka street sound.""")


# =============================================================================
# SLIDE 3 — DATA CLEANING BEFORE VS. AFTER (ODS_NEW)
# =============================================================================
s3 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s3,
    "02 · Label Inspection & Cleaning (ODS_New)",
    "Checking Bounding Boxes Before and After Cleaning",
    ("Bounding Boxes:", "Each vehicle label is stored as four normalized coordinates (center x, center y, width, height) that must stay within 0 and 1."),
    3
)

add_image_card(s3, "fig01.png", 0.55, 1.56, 12.23, 3.30,
               "Figure 1: Out-of-bounds box overflow before cleaning — 1,324 boxes extended past image borders, mostly on the bottom and left edges.")

add_table_styled(
    s3, 0.55, 5.02, 7.35, 1.92,
    headers=["Stage", "Total Boxes", "Out-of-Bounds", "Invalid Params", "Max Overflow"],
    rows=[
        ["Raw annotations (labels/)", "81,542", "1,324 (1,230 files)", "20", "23.54%"],
        ["Cleaned annotations", "81,542", "0", "0", "0.00%"],
    ],
    right_align_cols={1, 2, 3, 4}, font_size=10, col_widths=[2.75, 1.05, 1.45, 1.05, 1.05]
)

add_card(s3, 8.10, 5.02, 4.68, 1.92, "Summary of Fixes", [
    ("Coordinate clipping: ", "Clipped all 1,324 overhanging boxes cleanly to [0, 1] without losing any valid object."),
    ("Metadata cleanup: ", "Removed a trailing tab character found on 'Pickup' in Classes.txt."),
    ("File integrity: ", "Confirmed 0 corrupt images and exact 1-to-1 pairing across all 17,326 photos."),
], accent=GREEN, bg=GREEN_SOFT, title_size=11.5, body_size=10.3)

add_notes(s3, """Inspecting the raw ODS_New labels revealed 1,324 bounding boxes extending outside the image frame (up to 23.54% off the left edge in one rainy image), 20 out-of-range coordinates, and a hidden tab character in Classes.txt.
Clipping those coordinates brought invalid boxes down to zero while keeping all 81,542 annotations intact.""")


# =============================================================================
# SLIDE 4 — CLASS IMBALANCE & WEATHER SKEW
# =============================================================================
s4 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s4,
    "03 · Class Balance & Weather Subsets (ODS_New)",
    "Vehicle Counts, Class Imbalance, and Weather Skew",
    ("Class Imbalance:", "When common vehicles appear 10 times more often than rare ones, a detector can achieve high average accuracy while still missing rare classes."),
    4
)

add_image_card(s4, "fig03.png", 0.55, 1.56, 12.23, 3.82,
               "Figure 2: Counts across all 17 vehicle classes (left) and percentage breakdown within each weather subset (right).")

add_card(s4, 0.55, 5.52, 3.92, 1.48, "10.7x Class Imbalance",
         "Rickshaw (14.1%), Car (13.0%), Pedestrian (13.0%), and CNG (12.9%) make up 53% of all labels; Wheelbarrow is 1.3% (1,072 boxes).",
         accent=BLUE, title_size=11.5, body_size=10.3)

add_card(s4, 4.70, 5.52, 3.92, 1.48, "Weather Subset Skew",
         "Foggy_Image is 66.3% Trucks (vs. 2.9% in normal images), and Foggy Taton contains 0% Legunas or Wheelbarrows.",
         accent=AMBER_BDR, bg=AMBER_SOFT, title_size=11.5, body_size=10.3)

add_card(s4, 8.85, 5.52, 3.93, 1.48, "Evaluation Implication",
         "We will report per-class accuracy alongside overall mAP and stratify splits so rare vehicles are evenly represented.",
         accent=GREEN, bg=GREEN_SOFT, title_size=11.5, body_size=10.3)

add_notes(s4, """Looking at the 17 classes, the top four cover over half the dataset while rare local vehicles like Wheelbarrow and Bhotbhoti appear ~10.7x less frequently.
The right heatmap also shows that Foggy_Image is heavily skewed toward Trucks (66.3%), likely from highway footage — something we need to keep in mind when evaluating weather robustness.""")


# =============================================================================
# SLIDE 5 — WEATHER IMAGE QUALITY & CROWDING
# =============================================================================
s5 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s5,
    "04 · Image Quality & Scene Density (ODS_New)",
    "Visibility Under Rain and Fog, and Object Crowding",
    ("Image Metrics:", "Brightness measures overall light level, contrast measures intensity spread, and Laplacian variance measures edge sharpness (lower = blurrier)."),
    5
)

add_image_card(s5, "fig02.png", 0.55, 1.56, 12.23, 2.75,
               "Figure 3: Brightness, contrast, and edge sharpness across normal frames (14,521) and adverse weather subsets (2,805 rainy/foggy).")

add_image_card(s5, "fig04.png", 0.55, 4.44, 7.45, 2.58,
               "Figure 4: Spatial distribution of box centers (road band near Y = 0.65) and objects per image (mean 4.71, max 73).")

add_card(s5, 8.20, 4.44, 4.58, 2.58, "Main Observations", [
    ("Sharpness drop in fog: ", "Median sharpness falls 3x to 5x from normal scenes (3,175) to Foggy Taton (580) and Foggy_Image (959)."),
    ("Mixed image sizes: ", "65.9% are 1280x720, 14.5% are 1920x1080, along with several cropped/portrait aspect ratios."),
    ("Dense traffic scenes: ", "Average density is 4.71 objects per frame, but crowded intersections reach up to 73 labeled objects."),
], accent=BLUE, title_size=12, body_size=10.5)

add_notes(s5, """Fog and rain reduce both brightness and edge sharpness noticeably (a 3x to 5x drop in Laplacian variance).
Figure 4 also shows where vehicles sit in the frame — mostly along the lower-middle road band around Y = 0.65 — with crowded scenes packing up to 73 objects into a single frame.""")


# =============================================================================
# SLIDE 6 — OCCLUSION & SAME-CLASS OVERLAP
# =============================================================================
s6 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s6,
    "05 · Occlusion Analysis (ODS_New)",
    "Measuring Vehicle Overlap and Same-Class Ambiguity",
    ("Intersection over Union (IoU):", "A 0% to 100% score measuring how much two bounding boxes overlap. Above 30% (IoU > 0.3), one object heavily occludes another."),
    6
)

add_image_card(s6, "fig05.png", 0.55, 1.56, 6.95, 5.42,
               "Figure 5: Overlapping bounding-box pairs (IoU > 0.3) across top-10 classes. Diagonal entries show same-class overlaps.")

add_card(s6, 7.72, 1.56, 5.06, 1.65, "1. Same-Class Overlap ('Multi-Impersonation')", [
    ("431 crowded images (520 pairs) ", "contain severe overlap (IoU > 0.3)."),
    ("25.0% (130 pairs) are same-class: ", "Car–Car (26), Motorbike–Motorbike (20), Rickshaw–Rickshaw (15), Bus–Bus (15)."),
], accent=RED, bg=RED_SOFT, title_size=12, body_size=10.8)

add_card(s6, 7.72, 3.36, 5.06, 1.72, "2. Car vs. MPV Overlap (123 Pairs)", [
    ("Largest cell in the matrix: ", "123 overlapping pairs between Car and MPV."),
    ("Likely cause: ", "Visual similarity between sedans, SUVs, and MPVs leads to occasional double-labeling on the same vehicle."),
], accent=AMBER_BDR, bg=AMBER_SOFT, title_size=12, body_size=10.8)

add_card(s6, 7.72, 5.23, 5.06, 1.75, "3. Connection to PCFG Tracking", [
    ("Limits of appearance matching: ", "When two similar CNGs or Rickshaws cross, pixel appearance alone is easy to confuse."),
    ("Role of motion syntax: ", "Tracking motion patterns (cruise -> slow -> turn) helps separate which tracklet belongs to which vehicle."),
], accent=BLUE, bg=BLUE_SOFT, title_size=12, body_size=10.8)

add_notes(s6, """To quantify occlusion directly in our dataset, we computed pairwise IoU across all 81,542 boxes.
One-quarter of all heavy overlaps happen between vehicles of the exact same class — directly tying back to the 'multi-impersonation' risk where look-alike vehicles swap IDs. We also spotted 123 Car–MPV overlaps pointing to occasional annotator ambiguity between those two classes.""")


# =============================================================================
# SLIDE 7 — ANTI-LEAKAGE & 5-FOLD CROSS-VALIDATION
# =============================================================================
s7 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s7,
    "06 · Dataset Splitting (ODS_New)",
    "Preventing Frame Leakage in 5-Fold Cross-Validation",
    ("Data Leakage:", "Sequential frames in ODS_New look nearly identical; splitting them randomly puts near-duplicates in both training and testing, inflating validation scores."),
    7
)

add_image_card(s7, "fig06.png", 0.55, 1.56, 12.23, 3.00,
               "Figure 6: Perceptual Hash (pHash) fingerprint distance between consecutive frames. A natural valley at distance = 26 separates distinct scenes.")

add_table_styled(
    s7, 0.55, 4.72, 7.65, 2.28,
    headers=["Split Bucket", "Images", "Share", "Scene Groups", "Boxes", "Class PSI", "Class JSD"],
    rows=[
        ["Held-Out Test", "2,601", "15.01%", "904", "12,101", "0.00049", "0.00009"],
        ["Fold 0 (Val)", "2,945", "17.00%", "1,247", "14,637", "0.01080", "0.00194"],
        ["Fold 1 (Val)", "2,945", "17.00%", "1,174", "13,695", "0.00067", "0.00012"],
        ["Fold 2 (Val)", "2,944", "16.99%", "1,174", "13,706", "0.00064", "0.00011"],
        ["Fold 3 (Val)", "2,946", "17.00%", "1,181", "13,699", "0.00063", "0.00011"],
        ["Fold 4 (Val)", "2,945", "17.00%", "1,182", "13,704", "0.00062", "0.00011"],
    ],
    right_align_cols={1, 2, 3, 4, 5, 6}, font_size=9.2, col_widths=[1.45, 0.95, 0.95, 1.15, 1.05, 1.05, 1.05]
)

add_card(s7, 8.40, 4.72, 4.38, 2.28, "How the Splits Were Built", [
    ("Scene grouping (pHash): ", "A 64-bit visual fingerprint grouped 17,326 photos into 6,862 separate scene clusters."),
    ("No overlap across buckets: ", "All frames from the same sequence stay together (0 shared hashes between train and test)."),
    ("Balanced 5-Fold CV: ", "In 5-fold cross-validation, each fold serves once as validation while class ratios stay balanced (PSI <= 0.011)."),
], accent=GREEN, bg=GREEN_SOFT, title_size=11.5, body_size=10.2)

add_notes(s7, """Because ODS_New contains frames extracted sequentially from video clips, a random split would leak almost identical images between train and test.
We computed a 64-bit perceptual hash (pHash) for every image, segmented scenes at the histogram valley (distance = 26), and assigned all 6,862 groups into a 15% held-out test set plus 5 balanced validation folds with zero fingerprint overlap.""")


# =============================================================================
# SLIDE 8 — DMP CCTV VIDEOS
# =============================================================================
s8 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s8,
    "07 · Target CCTV Footage (DMP_Videos)",
    "Overview of the 5 Dhaka Metropolitan Police (DMP) CCTV Clips",
    ("Video Profiling:", "Each recording was inspected for resolution, frame rate (frames per second — FPS), lighting, motion level, and physical obstructions."),
    8
)

add_image_card(s8, "fig08.png", 0.55, 1.56, 12.23, 2.15,
               "Figure 7: Mid-clip Full HD (1920x1080) frames from all 5 DMP CCTV recordings across 4 intersections.")

add_table_styled(
    s8, 0.55, 3.85, 12.23, 1.65,
    headers=["CCTV File", "Camera", "Resolution", "FPS", "Duration", "Motion Energy", "Visual Characteristics"],
    rows=[
        ["ch091_...163218.mp4", "ch091", "1920x1080", "25.1", "1.0 min", "22.05", "Busy bus stop with dense Rickshaw and Pedestrian traffic"],
        ["ch092_...161832 / 162500", "ch092 (x2)", "1920x1080", "25.1", "2 x 1.0 min", "11.50", "Noticeable sun glare and haze reducing color saturation"],
        ["ch093_...152012_002.mp4", "ch093", "1920x1080", "50.0", "13.4 min", "20.26", "PTZ camera with a large metal pole cutting across moving buses"],
        ["ch095_...171010_011.mp4", "ch095", "1920x1080", "25.0", "70.9 min", "26.50", "Wide yellow-box junction with traffic police and highest motion"],
    ],
    right_align_cols={3, 4, 5}, font_size=9.4, col_widths=[2.05, 1.00, 1.15, 0.65, 1.05, 1.15, 5.18]
)

add_rect(s8, 0.55, 5.66, 12.23, 1.32, AMBER_SOFT, border_color=AMBER_BDR, border_pt=0.9, rounded=True)
add_rect(s8, 0.55, 5.66, 0.10, 1.32, AMBER_BDR)
add_textbox(s8, 0.78, 5.75, 11.8, 0.30, "Tracking Insights From the 4 Cameras", size=12, bold=True, color=AMBER)
add_bullets(s8, 0.78, 6.06, 11.8, 0.88, [
    ("Heavy obstruction in ch093: ", "The center pole splits passing buses and cars into separate tracklets, giving a realistic test case for tracklet stitching."),
    ("Clip selection for labeling: ", "From 87.3 total minutes, we selected 7 busy 25-second windows across all 4 cameras for manual track verification in CVAT."),
], size=10.5, space_after=3)

add_notes(s8, """All 5 DMP recordings are 1920x1080 H.264 video totaling 87.3 minutes.
Visual inspection showed distinct conditions across cameras: heavy glare in ch092, a large metal pole bisecting traffic in ch093, and a wide multi-lane intersection in ch095. We shortlisted 7 busy 25-second segments across all 4 cameras for manual ground-truth verification.""")


# =============================================================================
# SLIDE 9 — INTER-DATASET DOMAIN SHIFT (PSI & JSD)
# =============================================================================
s9 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s9,
    "08 · Visual Domain Shift (ODS_New vs. DMP_Videos)",
    "Measuring the Difference Between Training Images and CCTV",
    ("PSI & JSD:", "Population Stability Index (PSI) and Jensen-Shannon Divergence (JSD) quantify how much two datasets differ (PSI < 0.10 small, 0.10–0.25 moderate, > 0.25 large)."),
    9
)

add_image_card(s9, "fig09.png", 0.55, 1.56, 12.23, 3.45,
               "Figure 8: Feature distribution shift between ODS_New and DMP_Videos with 95% bootstrap confidence intervals (all KS-test p < 10^-28).")

add_card(s9, 0.55, 5.18, 3.92, 1.80, "Largest Shifts: Contrast & Saturation",
         "Contrast (PSI = 9.62, JSD = 0.60) and Saturation (PSI = 8.01, JSD = 0.58) differ most, as CCTV footage looks flatter and hazier than street photos.",
         accent=RED, bg=RED_SOFT, title_size=11.5, body_size=10.5)

add_card(s9, 4.70, 5.18, 3.92, 1.80, "Per-Camera Comparison",
         "The sun-glare camera (ch092) shows the largest visual gap (mean PSI = 8.36), while ch091 and ch095 sit around mean PSI ~ 7.1.",
         accent=AMBER_BDR, bg=AMBER_SOFT, title_size=11.5, body_size=10.5)

add_card(s9, 8.85, 5.18, 3.93, 1.80, "Adjustment for Detector Training",
         "To bridge this visual gap, we will apply stronger color, saturation, brightness, and contrast augmentations while training YOLO on ODS_New.",
         accent=GREEN, bg=GREEN_SOFT, title_size=11.5, body_size=10.5)

add_notes(s9, """Because our detector trains on ODS_New but runs on DMP CCTV, we measured the visual shift directly with PSI, JSD, and two-sample KS tests.
Every visual feature shifts significantly, led by contrast (9.62) and color saturation (8.01). Using color and contrast data augmentation during YOLO training directly addresses this gap.""")


# =============================================================================
# SLIDE 10 — DIMENSIONALITY REDUCTION (PCA, t-SNE, UMAP)
# =============================================================================
s10 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s10,
    "09 · Visual Embeddings (PCA, t-SNE & UMAP)",
    "Visualizing Image and CCTV Neighborhoods in 2D",
    ("Dimensionality Reduction:", "A pretrained ResNet-18 network summarizes each image as 512 numbers. PCA (linear) and t-SNE/UMAP (non-linear) project them to 2D so similar scenes cluster together."),
    10
)

add_image_card(s10, "fig10.png", 0.55, 1.56, 12.23, 3.30,
               "Figure 9: PCA cumulative variance, PCA 2D, t-SNE, and UMAP projections of ResNet-18 features across ODS_New subsets and DMP cameras.")

add_card(s10, 0.55, 5.04, 3.92, 1.94, "1. Distinct Camera Clusters",
         "In t-SNE and UMAP, ch091 (blue), ch092 (orange), ch093 (green), and ch095 (red) form four separate clusters, reflecting their distinct viewpoints.",
         accent=BLUE, title_size=11.5, body_size=10.4)

add_card(s10, 4.70, 5.04, 3.92, 1.94, "2. Domain Overlap Patterns",
         "ch095 sits closest to ODS_New clear road frames (pink), whereas ODS:Foggy_Image (brown) forms an isolated cluster tied to its 66% truck share.",
         accent=AMBER_BDR, bg=AMBER_SOFT, title_size=11.5, body_size=10.4)

add_card(s10, 8.85, 5.04, 3.93, 1.94, "3. Linear vs. Non-Linear Views",
         "PCA captures overall spread (~50 components reach ~70% variance), while t-SNE and UMAP highlight local visual groupings across cameras and weather.",
         accent=GREEN, bg=GREEN_SOFT, title_size=11.5, body_size=10.4)

add_notes(s10, """Each point represents one image summarized by 512 visual features from ResNet-18, compressed onto a 2D map.
Close dots look visually similar to a neural network. Each DMP camera forms its own cluster, and ch095 lies closest to the regular ODS_New images.""")


# =============================================================================
# SLIDE 11 — AUDIO MODALITY: DMP SILENCE AUDIT + NOISYSOUNDBD
# =============================================================================
s11 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s11,
    "10 · Audio Modality Analysis",
    "CCTV Audio Check and Dhaka Street Recordings (NoisySoundBD)",
    ("Sound Level (dBFS):", "Decibels Full Scale (dBFS) measures digital audio loudness: 0 is maximum, around -20 is loud street sound, below -45 is static floor, and -160 is silence."),
    11
)

add_table_styled(
    s11, 0.55, 1.56, 7.60, 1.75,
    headers=["DMP CCTV Video", "Audio Stream", "RMS Loudness", "Observation"],
    rows=[
        ["ch091_...163218.mp4", "8 kHz AAC", "-46.92 dBFS", "Background static floor only"],
        ["ch092_...161832 / 162500", "8 kHz AAC", "-53.08 dBFS", "Background static floor only"],
        ["ch093 & ch095 (long clips)", "8 kHz AAC", "-160.00 dBFS", "Digital silence (all zeros)"],
    ],
    right_align_cols={2}, font_size=9.5, col_widths=[2.25, 1.15, 1.30, 2.90]
)

add_card(s11, 8.35, 1.56, 4.43, 1.75, "Adding Local Dhaka Audio",
         "Since the CCTV cameras do not capture live street sound, we use 775 geotagged Dhaka clips from NoisySoundBD (Mendeley Data) to pair acoustic context with video.",
         accent=AMBER_BDR, bg=AMBER_SOFT, title_size=11.5, body_size=10.3)

add_image_card(s11, "fig11.png", 0.55, 3.46, 12.23, 3.54,
               "Figure 10: NoisySoundBD (775 clips) — Traffic and construction average ~13 dB louder than misc; construction has ~2x higher spectral centroid (3,320 Hz vs. 1,633 Hz).")

add_notes(s11, """Checking the audio streams inside all 5 DMP videos confirmed that none contain live traffic sound — two are pure digital silence (-160 dBFS) and three contain only quiet electronic noise floor (-47 to -53 dBFS).
Using NoisySoundBD gives us 775 real Dhaka recordings where traffic, construction, and ambient sounds separate clearly in loudness and pitch.""")


# =============================================================================
# SLIDE 12 — WAVEFORMS, MEL-SPECTROGRAMS & BANDWIDTH CUTOFF
# =============================================================================
s12 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s12,
    "11 · Audio Signal Inspection (NoisySoundBD)",
    "Waveforms, Mel-Spectrograms, and Recording Artifacts",
    ("Audio Plots:", "A waveform shows amplitude over time (left); a Mel-spectrogram shows sound energy across frequency/pitch over time (right, brighter = louder)."),
    12
)

add_image_card(s12, "fig12.png", 0.55, 1.56, 7.15, 5.42,
               "Figure 11: Sample waveforms and Log-Mel spectrograms per class (notice the dark frequency cutoff above 4.5 kHz in the traffic clip).")

add_card(s12, 7.90, 1.56, 4.88, 1.68, "1. Metadata and Sample-Rate Standardization", [
    ("Three JSON formats: ", "Sidecar metadata varies across flat, nested full, and minimal schemas; GPS is absent on ~50% of traffic clips."),
    ("Mixed sample rates: ", "Clips arrive at 44.1 kHz and 48 kHz; all audio is resampled uniformly to 22,050 Hz mono."),
], accent=BLUE, title_size=11.5, body_size=10.4)

add_card(s12, 7.90, 3.39, 4.88, 1.82, "2. Bandwidth Cutoff in Traffic Clips", [
    ("Narrowband ceiling: ", "The traffic spectrogram drops to black above ~4.5 kHz, and some clips run 15 s instead of 5 s."),
    ("How we handle this: ", "Capping MFCC features at fmax = 4,000 Hz prevents the classifier from relying on recording bandwidth instead of traffic sound."),
], accent=RED, bg=RED_SOFT, title_size=11.5, body_size=10.4)

add_card(s12, 7.90, 5.36, 4.88, 1.62, "3. Leak-Free 5-Fold Audio Splits", [
    ("Long continuous session: ", "One construction recording spanned 222 consecutive 5-second chunks."),
    ("Temporal-block grouping: ", "Partitioned into ~25-clip contiguous blocks for 15% test + 5 balanced folds (PSI <= 0.00014)."),
], accent=GREEN, bg=GREEN_SOFT, title_size=11.5, body_size=10.4)

add_notes(s12, """Inspecting the Mel-spectrograms caught an important recording artifact: some traffic clips have a sharp frequency cutoff around 4.5 kHz.
If left unchecked, an audio classifier could cheat by detecting the empty upper band rather than actual traffic cues. Capping feature extraction at 4,000 Hz removes that bias. We also grouped consecutive chunks into temporal blocks to keep our 5-fold audio splits leak-free.""")


# =============================================================================
# SLIDE 13 — EXTERNAL AUDIO COMPARISON (DHAKA VS. ESC-50)
# =============================================================================
s13 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s13,
    "12 · Cross-Dataset Audio Comparison (NoisySoundBD vs. ESC-50)",
    "Comparing Dhaka Street Audio Against Global Urban Clips",
    ("External Reference:", "We compared Dhaka's NoisySoundBD against 240 traffic and weather clips from the public ESC-50 benchmark to measure cross-dataset acoustic shift."),
    13
)

add_image_card(s13, "fig13.png", 0.55, 1.56, 12.23, 3.15,
               "Figure 12: PCA, t-SNE, and UMAP projections of 33 acoustic features (MFCCs and spectral statistics) comparing Dhaka and ESC-50 clips.")

add_table_styled(
    s13, 0.55, 4.88, 6.75, 2.12,
    headers=["Acoustic Feature", "PSI", "JSD (bits)", "KS p-value", "Shift Level"],
    rows=[
        ["Spectral Flatness", "0.6109", "0.1051", "4.7e-08", "Significant (> 0.25)"],
        ["RMS Loudness (dBFS)", "0.4546", "0.0786", "1.8e-04", "Significant (> 0.25)"],
        ["Spectral Bandwidth", "0.4008", "0.0696", "8.7e-09", "Significant (> 0.25)"],
        ["Silence Ratio", "0.3969", "0.0643", "4.4e-03", "Significant (> 0.25)"],
        ["Spectral Centroid", "0.1472", "0.0259", "5.7e-03", "Moderate (0.10–0.25)"],
    ],
    right_align_cols={1, 2, 3}, font_size=9.4, col_widths=[2.25, 0.80, 0.95, 1.05, 1.70]
)

add_card(s13, 7.50, 4.88, 5.28, 2.12, "Key Takeaways", [
    ("Higher acoustic density in Dhaka: ", "Dhaka street clips are louder with less silence than ESC-50 clips (PSI 0.40–0.61, p < 0.006)."),
    ("Shared traffic structure: ", "In the UMAP projection, Dhaka traffic (green) sits right beside ESC-50 traffic (purple), showing transferable acoustic cues."),
    ("Distinct non-traffic class: ", "Construction audio forms a well-separated cluster away from road traffic."),
], accent=BLUE, title_size=11.5, body_size=10.3)

add_notes(s13, """Comparing NoisySoundBD against 240 traffic and weather clips from ESC-50 quantifies how Dhaka street acoustics differ from global recordings.
Although Dhaka clips are louder and denser (PSI 0.40 to 0.61), the UMAP map shows Dhaka traffic aligning closely with ESC-50 traffic, which is encouraging for cross-dataset generalization.""")


# =============================================================================
# SLIDE 14 — NEXT STEPS BASED ON EDA FINDINGS
# =============================================================================
s14 = prs.slides.add_slide(BLANK_LAYOUT)
add_header(
    s14,
    "13 · Summary & Next Work",
    "Next Steps Informed by These EDA Findings",
    ("Connecting Analysis to Implementation:", "Each data issue found during EDA directly shapes how we train the detector, verify CCTV tracks, classify audio, and evaluate the PCFG stitcher."),
    14
)

steps = [
    ("1", "Vehicle Detector (YOLO)", BLUE, [
        ("Training setup: ", "Train 5-fold YOLO models on Kaggle using the cleaned labels and leak-free splits."),
        ("Handling domain shift: ", "Apply stronger HSV saturation and contrast augmentation to address the PSI = 9.62 CCTV gap."),
        ("Evaluation: ", "Report per-class mAP and compare clear vs. rainy/foggy subsets."),
    ]),
    ("2", "CCTV Tracking & Labels", AMBER_BDR, [
        ("Baseline trackers: ", "Run ByteTrack and OC-SORT on the 7 shortlisted 25-second clips across all 4 DMP cameras."),
        ("Occlusion focus: ", "Use ch093's center pole and dense same-class crossings as occlusion test cases."),
        ("Ground truth: ", "Verify track IDs in CVAT and run external MOT testing on UA-DETRAC."),
    ]),
    ("3", "Acoustic Context Model", GREEN, [
        ("Training setup: ", "Train a 5-fold MFCC classifier on NoisySoundBD temporal-block splits."),
        ("Avoiding bandwidth bias: ", "Cap features at fmax = 4 kHz to neutralize the 4.5 kHz narrowband cutoff."),
        ("External check: ", "Output discrete audio symbols and test cross-dataset transfer on ESC-50."),
    ]),
    ("4", "PCFG Stitching & XAI", RGBColor(0x6D, 0x28, 0xD9), [
        ("Grammar stitching: ", "Combine motion and audio symbols in a PCFG stitcher vs. Kalman, n-gram, Markov, and HMM baselines."),
        ("Explainability: ", "Inspect stitch decisions with Parse Trees, SHAP, LIME, and Grad-CAM."),
        ("Reporting: ", "Evaluate with HOTA, IDF1, ID switches, confidence intervals, and significance tests."),
    ]),
]
for i, (badge, title, acc, items) in enumerate(steps):
    lx = 0.55 + i * 3.12
    add_rect(s14, lx, 1.62, 2.94, 4.10, WHITE, border_color=BORDER, border_pt=0.8, rounded=True)
    add_rect(s14, lx, 1.62, 2.94, 0.42, acc, rounded=False)
    add_textbox(s14, lx + 0.10, 1.67, 2.74, 0.34, f"{badge}.  {title}", size=11.5, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE)
    add_bullets(s14, lx + 0.12, 2.16, 2.70, 3.44, items, size=10.8, space_after=8, line_spacing=1.20)

add_rect(s14, 0.55, 5.95, 12.23, 1.02, NAVY, rounded=True)
add_textbox(s14, 0.80, 6.06, 11.73, 0.34,
            "Summary: All Three Modalities Audited, Cleaned, and Split Without Leakage",
            size=14, bold=True, color=WHITE)
add_textbox(s14, 0.80, 6.42, 11.73, 0.46,
            "17,326 road images (0 remaining label errors)  ·  5 Full HD DMP CCTV recordings (4 cameras)  ·  775 Dhaka audio clips + 240 ESC-50 clips  ·  Balanced 5-fold CV splits",
            size=10.8, color=LIGHT_TEXT)

add_notes(s14, """To summarize, our EDA identified four concrete issues before modeling: 1,324 overhanging bounding boxes, sequential frame leakage, large contrast and saturation shift on CCTV, and a 4.5 kHz bandwidth cutoff in traffic audio.
Addressing each of those upfront puts our upcoming detector training, CVAT tracking verification, audio modeling, and PCFG stitching on solid ground. Thank you — happy to take any questions.""")


prs.save(str(OUT_PPTX))
print(f"Saved presentation: {OUT_PPTX} ({len(prs.slides)} slides, {OUT_PPTX.stat().st_size / (1024**2):.2f} MB)")

issues = []
for idx, slide in enumerate(prs.slides, start=1):
    for s in slide.shapes:
        l = s.left.inches
        t = s.top.inches
        r = l + s.width.inches
        b = t + s.height.inches
        if l < -0.02 or t < -0.02 or r > SLIDE_W + 0.02 or b > SLIDE_H + 0.02:
            issues.append((idx, s.name, round(l, 2), round(t, 2), round(r, 2), round(b, 2)))
print(f"Geometric bounds QA issues: {len(issues)}")
