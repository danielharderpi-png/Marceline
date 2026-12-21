import os
from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

DOCS_DIR = "./docs"
os.makedirs(DOCS_DIR, exist_ok=True)

# 1. Plain Text (.txt) - Tests raw sliding-window chunking
txt_path = os.path.join(DOCS_DIR, "backup_retention_policy.txt")
with open(txt_path, "w", encoding="utf-8") as f:
  f.write("""BACKUP RETENTION AND ARCHIVAL SPECIFICATION
Primary database dumps run daily at 01:00 UTC to /mnt/storage/backups/db_main.
Differential backups execute every 4 hours between 06:00 and 22:00 UTC.
Cold tape archival: Backups older than 30 days are migrated to offline LTO-8 tape storage.
Tape pickup occurs every first Tuesday of the month via SecureVault logistics.
Encryption standard: All local archives must use AES-256-XTS with key rotation every 90 days.
""")
print(f"Generated: {txt_path}")

# 2. Markdown (.md) - Tests header-delimited section splitting
md_path = os.path.join(DOCS_DIR, "incident_response_playbook.md")
with open(md_path, "w", encoding="utf-8") as f:
  f.write("""# Incident Response Playbook

## Severity 1 Critical Escalation
When critical network degradation exceeds 15 minutes, notify the On-Call Lead via PagerDuty.
If primary VoIP is unreachable, bridge via internal radio frequency 462.5625 MHz (Channel 1).
Master override keycode for physical server cage B is 'Bravo-774-Delta'.

## Ransomware Quarantine Procedure
Immediately sever uplink ports on core switch CS-01 (ports 45 through 48).
Do NOT power down affected hypervisors; place memory into freeze-dump mode using script `/opt/sec/freeze_mem.sh`.
Broadcast an internal silence order across all active communication channels.

## Post Incident Review SLA
The post-mortem writeup must be completed within 72 hours of incident closure.
Root cause analysis documentation must be signed off by the Security Architect.
""")
print(f"Generated: {md_path}")

# 3. Word Document (.docx) - Tests paragraph tree extraction
docx_path = os.path.join(DOCS_DIR, "datacenter_ups_sop.docx")
doc = Document()
doc.add_heading("Datacenter UPS and Power Redundancy SOP", level=1)
doc.add_paragraph(
    "Primary power is fed from Utility Grid Line A with automatic transfer to"
    " Diesel Generator 02 within 12 seconds of fault detection."
)
doc.add_paragraph(
    "Battery Runtime: The Emerson Liebert NX UPS bank provides 22 minutes of"
    " battery run-time under 80% maximum rated load."
)
doc.add_paragraph(
    "Manual Bypass Switch: Located on Cabinet P-4. Turn the red keyed selector"
    " 90 degrees clockwise to engage manual maintenance bypass."
)
doc.add_paragraph(
    "Generator fuel capacity is 1,200 gallons of ultra-low sulfur diesel,"
    " providing approximately 48 hours of continuous runtime at full load."
)
doc.save(docx_path)
print(f"Created: {docx_path}")

# 4. PDF Document (.pdf) - Tests multi-page binary text streams
pdf_path = os.path.join(DOCS_DIR, "storage_cluster_specs.pdf")
c = canvas.Canvas(pdf_path, pagesize=letter)

# Page 1
c.drawString(72, 720, "Storage Cluster Architecture - NVMe Tier (Page 1)")
c.drawString(
    72,
    680,
    "Tier 0 Pool: 8x Samsung PM9A3 3.84TB U.2 NVMe drives configured in RAID-10.",
)
c.drawString(
    72,
    650,
    "Write Cache Policy: Write-back with battery-backed non-volatile RAM cache.",
)
c.drawString(
    72,
    620,
    "Target IOPS: Verified baseline 820,000 random read 4K IOPS over 100GbE"
    " RoCE.",
)
c.showPage()

# Page 2
c.drawString(72, 720, "Cold Storage Tier & Scrubbing Schedule (Page 2)")
c.drawString(
    72,
    680,
    "Tier 2 Pool: 24x Seagate Exos 20TB SAS drives configured in dual RAIDZ2.",
)
c.drawString(
    72,
    650,
    "ZFS Scrub Schedule: Automated pool scrubbing initiates on the 1st and 15th"
    " of every month at 03:00 UTC.",
)
c.drawString(
    72,
    620,
    "Maximum unrecoverable read error (URE) threshold is set to zero tolerance.",
)
c.save()
print(f"Created: {pdf_path}")