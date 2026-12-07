from docx import Document
from docx.shared import Pt, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

doc = Document()

style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(9)

# Title
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.LEFT
run = title.add_run('Table 2: ')
run.bold = True
run.font.size = Pt(10)
run.font.name = 'Times New Roman'
run = title.add_run('Characteristics of Training, Validation, Test, and Clinical Validation Cohort Participants. DLCXAS inferences were generated from the Rad-DINO model with LoRA fine-tuning.')
run.font.size = Pt(10)
run.font.name = 'Times New Roman'

# Define rows: (label, train, val, test, clinical, low, inter, high, is_header, is_category, indent)
# All percentages rounded to integers (no decimals). Age kept with 1 decimal.
rows_data = [
    ('', 'Train\nCohort', 'Validation\nCohort', 'Test\nCohort', 'Clinical\nCohort', '', '', '', True, False, False),
    ('', '', '', '', '', 'Low', 'Intermediate', 'High', True, False, False),
    ('Number of participants', '3,702', '926', '1,157', '32,524', '10,854', '10,831', '10,839', False, False, False),
    ('Mean age, y (SD)', '56.2 (9.6)', '56.1 (9.5)', '56.4 (9.6)', '52.1 (11.2)', '44.0 (8.7)', '52.0 (9.1)', '60.1 (9.2)', False, False, False),
    ('Males, %', '59', '59', '58', '50', '28', '53', '68', False, False, False),
    ('Body mass index, %', '', '', '', '', '', '', '', False, True, False),
    ('<18.5kg/m\u00B2', '2', '2', '3', '4', '6', '3', '2', False, False, True),
    ('18.5-24.9kg/m\u00B2', '60', '61', '61', '64', '72', '63', '58', False, False, True),
    ('25-29.9kg/m\u00B2', '33', '32', '33', '29', '20', '31', '36', False, False, True),
    ('\u226530kg/m\u00B2', '5', '5', '4', '3', '2', '4', '4', False, False, True),
    ('FRS risk level, %\u1D43', '', '', '', '', '', '', '', False, True, False),
    ('Low', '26', '26', '24', '40', '70', '38', '14', False, False, True),
    ('Intermediate', '73', '73', '75', '58', '30', '62', '84', False, False, True),
    ('High', '1', '1', '2', '1', '0', '1', '3', False, False, True),
    ('Cigarette Smoking, %', '', '', '', '', '', '', '', False, True, False),
    ('Never', '42', '44', '42', '47', '61', '42', '39', False, False, True),
    ('Past', '27', '25', '26', '20', '12', '18', '31', False, False, True),
    ('Current', '15', '17', '18', '17', '15', '17', '18', False, False, True),
    ('Missing', '16', '15', '15', '16', '12', '23', '13', False, False, True),
    ('Total Cholesterol, %', '', '', '', '', '', '', '', False, True, False),
    ('<160mg/dL', '13', '12', '13', '12', '14', '10', '12', False, False, True),
    ('160-199mg/dL', '38', '37', '38', '39', '43', '37', '37', False, False, True),
    ('200-239mg/dL', '36', '37', '35', '35', '32', '37', '35', False, False, True),
    ('\u2265240mg/dL', '13', '14', '14', '14', '11', '16', '15', False, False, True),
    ('High-Density Lipoprotein Cholesterol, %', '', '', '', '', '', '', '', False, True, False),
    ('<40mg/dL', '12', '13', '11', '12', '8', '12', '14', False, False, True),
    ('40-49mg/dL', '28', '25', '29', '26', '21', '27', '29', False, False, True),
    ('50-59mg/dL', '27', '29', '27', '27', '28', '27', '27', False, False, True),
    ('\u226560mg/dL', '33', '33', '34', '35', '43', '33', '30', False, False, True),
    ('Hypertension, %\u1D47', '24', '23', '25', '15', '5', '13', '28', False, False, False),
]

ncols = 8
nrows = len(rows_data) + 1  # +1 for the DLCXAS spanning header

table = doc.add_table(rows=nrows, cols=ncols)
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.style = 'Table Grid'

# Helper to set cell text
def set_cell(row_idx, col_idx, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(9), indent=False):
    cell = table.cell(row_idx, col_idx)
    cell.text = ''
    p = cell.paragraphs[0]
    p.alignment = align
    if indent:
        p.paragraph_format.left_indent = Cm(0.5)
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = size
    run.bold = bold

# Row 0: Spanning header "Deep-Learning Chest X-ray Atherosclerosis Score" over cols 5-7
merged = table.cell(0, 5).merge(table.cell(0, 7))
p = merged.paragraphs[0]
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('Deep-Learning Chest X-ray Atherosclerosis Score')
run.bold = True
run.font.name = 'Times New Roman'
run.font.size = Pt(9)

# Leave cols 0-4 of row 0 empty
for c in range(5):
    set_cell(0, c, '')

# Fill remaining rows
for i, (label, train, val, test, clinical, low, inter_, high, is_header, is_category, indent) in enumerate(rows_data):
    r = i + 1

    lbl_align = WD_ALIGN_PARAGRAPH.LEFT
    val_align = WD_ALIGN_PARAGRAPH.CENTER

    bold = is_header or is_category

    set_cell(r, 0, label, bold=bold, align=lbl_align, indent=indent)
    set_cell(r, 1, train, bold=is_header, align=val_align)
    set_cell(r, 2, val, bold=is_header, align=val_align)
    set_cell(r, 3, test, bold=is_header, align=val_align)
    set_cell(r, 4, clinical, bold=is_header, align=val_align)
    set_cell(r, 5, low, bold=is_header, align=val_align)
    set_cell(r, 6, inter_, bold=is_header, align=val_align)
    set_cell(r, 7, high, bold=is_header, align=val_align)

# Set column widths
col_widths = [Cm(5.0), Cm(2.0), Cm(2.2), Cm(2.0), Cm(2.2), Cm(2.0), Cm(2.5), Cm(2.0)]
for row in table.rows:
    for idx, width in enumerate(col_widths):
        row.cells[idx].width = width

# Border helper
def set_cell_border(cell, **kwargs):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement('w:tcBorders')
    for edge, val in kwargs.items():
        element = OxmlElement(f'w:{edge}')
        element.set(qn('w:val'), val.get('val', 'single'))
        element.set(qn('w:sz'), val.get('sz', '4'))
        element.set(qn('w:color'), val.get('color', '000000'))
        element.set(qn('w:space'), val.get('space', '0'))
        tcBorders.append(element)
    tcPr.append(tcBorders)

# Make all borders none
for row in table.rows:
    for cell in row.cells:
        set_cell_border(cell,
            top={'val': 'none', 'sz': '0'},
            bottom={'val': 'none', 'sz': '0'},
            start={'val': 'none', 'sz': '0'},
            end={'val': 'none', 'sz': '0'})

# Add top border to row 0
for cell in table.rows[0].cells:
    set_cell_border(cell, top={'val': 'single', 'sz': '8', 'color': '000000'})

# Add bottom border to row 0 (under DLCXAS header)
for cell in table.rows[0].cells:
    set_cell_border(cell, bottom={'val': 'single', 'sz': '4', 'color': '000000'})

# Add bottom border to header row 2 (under Train/Val/Test/Clinical + Low/Intermediate/High)
for cell in table.rows[2].cells:
    set_cell_border(cell, bottom={'val': 'single', 'sz': '4', 'color': '000000'})

# Add bottom border to last data row
last_row = len(rows_data)
for cell in table.rows[last_row].cells:
    set_cell_border(cell, bottom={'val': 'single', 'sz': '8', 'color': '000000'})

# Footnotes
footnote = doc.add_paragraph()
footnote.alignment = WD_ALIGN_PARAGRAPH.LEFT
footnote.paragraph_format.space_before = Pt(4)
run = footnote.add_run('DL = deep learning, FRS = Framingham risk score.')
run.font.size = Pt(8)
run.font.name = 'Times New Roman'

footnote2 = doc.add_paragraph()
footnote2.alignment = WD_ALIGN_PARAGRAPH.LEFT
footnote2.paragraph_format.space_before = Pt(0)
run = footnote2.add_run('\u1D43 Calculated using age, sex, high-density lipoprotein cholesterol, systolic blood pressure, and smoker. ')
run.font.size = Pt(8)
run.font.name = 'Times New Roman'
run = footnote2.add_run('\u1D47 Self-reported history of antihypertensive medication.')
run.font.size = Pt(8)
run.font.name = 'Times New Roman'

# Set page to landscape
for section in doc.sections:
    section.orientation = 1
    new_width, new_height = section.page_height, section.page_width
    section.page_width = new_width
    section.page_height = new_height
    section.left_margin = Cm(2)
    section.right_margin = Cm(2)

output_path = '<PROJECT_DIR>/Table2_updated.docx'
doc.save(output_path)
print(f'Saved to {output_path}')
