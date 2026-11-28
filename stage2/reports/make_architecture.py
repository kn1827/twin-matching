"""Architecture figures of GNWT-TM: reports/gnwt_architecture.html + reports/img/*.svg (for the README).
Run from stage2/: python reports/make_architecture.py"""
from pathlib import Path
from html import escape as E

CH_SANS, CH_MONO = 0.60, 0.62


def mono_w(s, size):
    return len(s) * CH_MONO * size


class SVG:
    def __init__(self, slug, w, h, title, desc):
        self.slug, self.w, self.h = slug, w, h
        self.z, self.a, self.l, self.n = [], [], [], []   # zones, arrows, labels, nodes (paint order)
        self.title, self.desc = title, desc
        self.vy = 0  # top crop: content starts below this y

    def zone(self, x, y, w, h, label):
        lw = mono_w(label, 8) + 16
        self.z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" class="zone"/>'
                      f'<rect x="{x + 12}" y="{y + 4}" width="{lw:.0f}" height="12" rx="2" class="mask"/>'
                      f'<text x="{x + 12 + lw / 2:.0f}" y="{y + 13}" class="ey" text-anchor="middle">{E(label)}</text>')

    def node(self, x, y, w, h, tag, name, subs=(), kind="node", name_size=12):
        tw = mono_w(tag, 8) + 10
        s = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" class="mask"/>',
             f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" class="{kind}"/>',
             f'<rect x="{x + 8}" y="{y + 8}" width="{tw:.0f}" height="12" rx="2" class="tagbox {kind}-t"/>',
             f'<text x="{x + 8 + tw / 2:.0f}" y="{y + 17}" class="tg {kind}-tt" text-anchor="middle">{E(tag)}</text>']
        top = y + 24
        free = h - 24
        lines = 1 + len(subs)
        block = 16 + 14 * (lines - 1)
        ny = top + (free - block) / 2 + 12
        s.append(f'<text x="{x + w / 2}" y="{ny:.0f}" class="nm" style="font-size:{name_size}px" text-anchor="middle">{E(name)}</text>')
        for k, t in enumerate(subs):
            s.append(f'<text x="{x + w / 2}" y="{ny + 16 + 14 * k:.0f}" class="sl" text-anchor="middle">{E(t)}</text>')
        self.n.append("".join(s))

    def path(self, d, cls="ar", marker="arrow"):
        m = f' marker-end="url(#{self.slug}-{marker})"' if marker else ""
        self.a.append(f'<path d="{d}" class="{cls}"{m}/>')

    def label(self, cx, y_text, text, anchor="middle"):
        w = mono_w(text, 9) + 10
        x = cx - w / 2 if anchor == "middle" else cx
        tx = cx if anchor == "middle" else cx + w / 2
        self.l.append(f'<rect x="{x:.0f}" y="{y_text - 10}" width="{w:.0f}" height="13" rx="2" class="mask"/>'
                      f'<text x="{tx:.0f}" y="{y_text}" class="al" text-anchor="middle">{E(text)}</text>')

    def raw(self, s, layer="n"):
        getattr(self, layer).append(s)

    def render(self, standalone_css=None):
        defs = "".join(
            f'<marker id="{self.slug}-{n}" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">'
            f'<polygon points="0 0, 8 3, 0 6" class="{c}"/></marker>'
            for n, c in (("arrow", "mk"), ("arrow-accent", "mk-acc"))) + (
            f'<marker id="{self.slug}-arrow-open" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">'
            f'<polyline points="0 0, 8 3, 0 6" class="mk-open"/></marker>')
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" ' if standalone_css else "<svg ")
        style = f"<style>{standalone_css}</style>" if standalone_css else ""
        return (head + f'viewBox="0 {self.vy} {self.w} {self.h - self.vy}" role="img" aria-labelledby="{self.slug}-title {self.slug}-desc" '
                f'style="min-width:{self.w}px"><title id="{self.slug}-title">{E(self.title)}</title>'
                f'<desc id="{self.slug}-desc">{E(self.desc)}</desc>{style}<defs>{defs}</defs>'
                f'<rect y="{self.vy}" width="{self.w}" height="{self.h - self.vy}" class="bg"/>'
                + "".join(self.z + self.a + self.l + self.n) + "</svg>")


def legend(svg, y, items):
    svg.raw(f'<line x1="32" y1="{y - 12}" x2="{svg.w - 32}" y2="{y - 12}" class="rule"/>'
            f'<text x="32" y="{y + 8}" class="ey">CHÚ GIẢI</text>')
    x = 120
    for kind, text in items:
        if kind.startswith("line"):
            cls = "ar" + (" dash" if "dash" in kind else "") + (" acc" if "acc" in kind else "")
            svg.raw(f'<line x1="{x}" y1="{y + 4}" x2="{x + 28}" y2="{y + 4}" class="{cls}"/>')
        else:
            svg.raw(f'<rect x="{x}" y="{y - 4}" width="28" height="16" rx="3" class="{kind}"/>')
        svg.raw(f'<text x="{x + 36}" y="{y + 8}" class="sl" style="font-size:10px">{E(text)}</text>')
        x += 44 + len(text) * 6.2 + 28


# --------------------------------------------------------------------------------------- one architecture
W = 1600
d = SVG("gnwt-architecture", W, 1040, "Kiến trúc GNWT-TM",
        "Speed Dating cho hồ sơ mỗi người và a0 của Stage 1; trong Stage 2 hai twin, mỗi twin kẹp giữa bộ xử lý vào và ra, "
        "chỉ giao tiếp qua kênh hội thoại chung, mỗi bên có hồ sơ, niềm tin và thiện cảm riêng; bộ đọc ra đưa P(match) "
        "cho thuật toán matching của Stage 3, nhãn thật chỉ dùng khi đánh giá.")
d.vy = 64
d.zone(32, 272, 1536, 552, "STAGE 2 · HỘI THOẠI GIỮA HAI TWIN")
d.zone(56, 304, 608, 496, "BÊN A")
d.zone(680, 304, 240, 496, "KÊNH CHUNG")
d.zone(936, 304, 608, 496, "BÊN B")
d.zone(1032, 840, 256, 120, "STAGE 3 · KHUNG")


def mx(x, sgn):
    return x if sgn > 0 else W - x


for side, who, sgn in (("A", "B", 1), ("B", "A", -1)):
    def P(*seg):            # path from (x, y) pairs / commands, mirrored for side B
        out = []
        for s in seg:
            if isinstance(s, tuple):
                out.append(f"{mx(s[0], sgn)},{s[1]}")
            else:
                out.append(s)
        return " ".join(out)

    def box(x, w):
        return x if sgn > 0 else W - x - w

    d.path(f"M{mx(704, sgn)},116 H{mx(160, sgn)} Q{mx(152, sgn)},116 {mx(152, sgn)},124 V512")
    d.label(mx(420, sgn), 108, f"HỒ SƠ NGƯỜI {side}")
    d.path(f"M{mx(704, sgn)},384 H{mx(440, sgn)}"); d.label(mx(572, sgn), 376, f"{who} VỪA NÓI")
    d.path(f"M{mx(440, sgn)},424 H{mx(540, sgn)} Q{mx(548, sgn)},424 {mx(548, sgn)},432 V464")
    d.label(mx(490, sgn), 416, f"ĐÃ BIẾT VỀ {who}")
    d.path(f"M{mx(704, sgn)},488 H{mx(616, sgn)}"); d.label(mx(660, sgn), 480, "YÊU CẦU")
    d.path(f"M{mx(480, sgn)},520 H{mx(440, sgn)}")
    d.path(f"M{mx(440, sgn)},632 H{mx(480, sgn)}")
    d.path(f"M{mx(616, sgn)},656 H{mx(704, sgn)}"); d.label(mx(660, sgn), 648, "LƯỢT · ĐOÁN")
    d.path(f"M{mx(548, sgn)},688 V700 Q{mx(548, sgn)},708 {mx(540, sgn)},708 H{mx(440, sgn)}")
    d.label(mx(490, sgn), 732, "THẨM ĐỊNH")
    d.path(f"M{mx(224, sgn)},576 H{mx(264, sgn)}")
    d.path(f"M{mx(152, sgn)},640 V760 Q{mx(152, sgn)},768 {mx(160, sgn)},768 H{mx(704, sgn)}")
    d.label(mx(352, sgn), 760, "GIÁ TRỊ THẬT")
    d.node(box(80, 144), 512, 144, 128, "DỮ LIỆU", f"Hồ sơ của {side}", ["trả lời trước hẹn", "→ backstory, ký ức", f"chỉ phía {side} đọc"])
    d.node(box(264, 176), 360, 176, 80, "NIỀM TIN", f"{side} biết gì về {who}", ["đầu: tuổi · chủng tộc · ngành", f"+ mỗi mục {who} nói ra"])
    d.node(box(264, 176), 512, 176, 128, f"TWIN {side}", f"Twin của {side}",
           ["persona | agent | …", "giữ nguyên mã gốc", "chọn lượt (L2) · đoán", f"thẩm định {who} (L1 | L0)"], "ext")
    d.node(box(480, 136), 464, 136, 64, "VÀO", "Bộ xử lý vào", ["lọc · định dạng gốc"], "acc")
    d.node(box(480, 136), 624, 136, 64, "RA", "Bộ xử lý ra", ["parse · Σp = 1"], "acc")
    d.node(box(264, 176), 672, 176, 72, "THIỆN CẢM", f"a_t của {side} với {who}", ["neo a⁰ · κ⁺ / κ⁻", "không giảm → mở tầng"])

# top: data and Stage 1
d.path("M800,144 V184"); d.label(808, 168, "HỒ SƠ", anchor="left")
d.path("M800,240 V360"); d.label(808, 304, "a⁰ HAI CHIỀU", anchor="left")
d.node(704, 88, 192, 56, "DATA", "Speed Dating", ["hồ sơ · ItemBank"])
d.node(704, 184, 192, 56, "STAGE 1", "SRRM probit", ["a⁰(i→j), a⁰(j→i)"], "warm")
# channel
d.node(704, 360, 192, 424, "ENGINE", "Kênh hội thoại",
       ["nhật ký Act dùng chung", "", "GREET · ASK · ANSWER", "DISCLOSE · DISCUSS", "", "chính sách chọn mục", "trong tầng đang mở",
        "người kể: câu mẫu", "", "giá trị thật thắng", "mọi Act phát tới 2 twin", "", "T vòng; cuối mỗi vòng", "thẩm định → a_t"], "teal", 13)
# bottom: readout, Stage 3, evaluation
d.path("M800,784 V864"); d.label(808, 832, "a_T · DEC_T", anchor="left")
d.path("M896,900 H1056"); d.label(976, 892, "P(MATCH)")
d.path("M704,900 H544"); d.label(624, 892, "P(DEC)")
d.path("M280,900 H344", "ar dash")
d.node(704, 864, 192, 72, "READOUT", "Bộ đọc ra", ["P(dec_ij), P(dec_ji)", "cross-fit theo đợt"])
d.node(1056, 864, 208, 72, "STAGE 3", "Thuật toán matching", ["(chưa chọn thuật toán)"])
d.node(344, 864, 200, 72, "EVAL", "Đánh giá A0–A4", ["AUC · log-loss · bootstrap"])
d.node(80, 864, 200, 72, "NHÃN", "Nhãn thật (khóa)", ["dec · match · rating sau hẹn"])
d.raw('<text x="1320" y="884" class="co">Không có đường nào từ hồ sơ B</text>'
      '<text x="1320" y="904" class="co">tới twin A: A chỉ biết về B những</text>'
      '<text x="1320" y="924" class="co">gì B nói ra trong kênh.</text>')
legend(d, 1004, [("acc", "bộ xử lý quanh twin"), ("teal", "kênh chung (engine)"), ("ext", "twin thay được"),
                 ("warm", "Stage 1"), ("node", "dữ liệu · trạng thái"), ("line-dash", "nhãn, chỉ khi đánh giá")])

CSS = """
:root{--paper:#f4f6f8;--panel:#ffffff;--ink:#16202a;--muted:#5b6876;--soft:#56626f;--rule:#c9d2db;
--accent:#1d5fd1;--accent-tint:rgba(29,95,209,.08);--teal:#0f766e;--teal-tint:rgba(15,118,110,.08);
--warm:#b45309;--warm-tint:rgba(180,83,9,.08);--zone:rgba(22,32,42,.025)}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--paper:#0f151b;--panel:#17202a;--ink:#e4eaf0;
--muted:#97a4b2;--soft:#9aa7b5;--rule:#33404d;--accent:#6ea2ff;--accent-tint:rgba(110,162,255,.12);--teal:#4fd1c1;
--teal-tint:rgba(79,209,193,.10);--warm:#f0a35a;--warm-tint:rgba(240,163,90,.10);--zone:rgba(228,234,240,.03);color-scheme:dark}}
:root[data-theme="dark"]{--paper:#0f151b;--panel:#17202a;--ink:#e4eaf0;--muted:#97a4b2;--soft:#9aa7b5;--rule:#33404d;
--accent:#6ea2ff;--accent-tint:rgba(110,162,255,.12);--teal:#4fd1c1;--teal-tint:rgba(79,209,193,.10);--warm:#f0a35a;
--warm-tint:rgba(240,163,90,.10);--zone:rgba(228,234,240,.03);color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.6 'Inter',system-ui,sans-serif;
padding:2.5rem max(16px,env(safe-area-inset-right,0px)) 4rem max(16px,env(safe-area-inset-left,0px))}
.wrap{max-width:1280px;margin:0 auto;display:flex;flex-direction:column;gap:2.6rem}
h1,h2{font-family:'Space Grotesk',system-ui,sans-serif;margin:0;line-height:1.2;text-wrap:balance}
h1{font-size:clamp(1.7rem,3vw+.6rem,2.3rem);font-weight:700}h2{font-size:1.35rem;font-weight:600}
.eyebrow{font:500 .72rem 'Geist Mono',ui-monospace,monospace;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}
p{margin:0;max-width:80ch}.lede{color:var(--muted)}
section{display:flex;flex-direction:column;gap:.9rem}
.diagram-container{width:100%;overflow-x:auto;border:1px solid var(--rule);border-radius:8px}
svg{width:100%;display:block}
@media print{.diagram-container{overflow-x:visible}svg{min-width:0!important}}
.cards{display:grid;grid-template-columns:1.1fr 1fr .9fr;gap:1rem}
@media (max-width:820px){.cards{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:1rem 1.1rem;min-width:0}
.card h3{font:600 .92rem 'Inter',sans-serif;margin:0 0 .5rem}
.card ul{margin:0;padding-left:1.1rem;color:var(--muted);font-size:.86rem;display:flex;flex-direction:column;gap:.3rem}
code{font:.82em 'Geist Mono',ui-monospace,monospace;background:var(--zone);border:1px solid var(--rule);padding:0 .25rem;border-radius:3px}
.bg,.mask{fill:var(--paper)}.zone{fill:var(--zone);stroke:var(--rule);stroke-width:.8}
.node{fill:var(--panel);stroke:var(--ink);stroke-width:1}.acc{fill:var(--accent-tint);stroke:var(--accent);stroke-width:1.4}
.teal{fill:var(--teal-tint);stroke:var(--teal);stroke-width:1.2}.warm{fill:var(--warm-tint);stroke:var(--warm);stroke-width:1.2}
.ext{fill:var(--panel);stroke:var(--muted);stroke-width:1.2;stroke-dasharray:5 4}
.tagbox{fill:transparent;stroke-width:.8}.node-t{stroke:var(--ink)}.acc-t{stroke:var(--accent)}.teal-t{stroke:var(--teal)}
.warm-t{stroke:var(--warm)}.ext-t{stroke:var(--muted);stroke-dasharray:none}
.tg{font:500 8px 'Geist Mono',ui-monospace,monospace;letter-spacing:.08em}.node-tt{fill:var(--ink)}.acc-tt{fill:var(--accent)}
.teal-tt{fill:var(--teal)}.warm-tt{fill:var(--warm)}.ext-tt{fill:var(--muted)}
.nm{font-family:'Inter',system-ui,sans-serif;font-weight:600;fill:var(--ink)}
.sl{font:9px 'Geist Mono',ui-monospace,monospace;fill:var(--muted)}
.ey{font:500 8px 'Geist Mono',ui-monospace,monospace;letter-spacing:.14em;fill:var(--soft)}
.al{font:500 9px 'Geist Mono',ui-monospace,monospace;letter-spacing:.06em;fill:var(--soft)}
.co{font:italic 13px 'Space Grotesk',system-ui,sans-serif;fill:var(--muted)}
.ar{fill:none;stroke:var(--muted);stroke-width:1.2}.dash{stroke-dasharray:5 4}.acc.ar,.ar.acc{stroke:var(--accent);fill:none}
.mk{fill:var(--muted)}.mk-open{fill:none;stroke:var(--muted);stroke-width:1.2}.mk-acc{fill:var(--accent)}.rule{stroke:var(--rule);stroke-width:.8}
.life{stroke:var(--rule);stroke-width:1;stroke-dasharray:3 3}.act{fill:var(--zone);stroke:var(--muted);stroke-width:.8}
.frame{fill:var(--zone);stroke:var(--rule);stroke-width:1}.tab{fill:var(--paper);stroke:var(--rule);stroke-width:1}
.divider{stroke:var(--rule);stroke-width:1;stroke-dasharray:4 3}
"""

page = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Kiến trúc GNWT-TM</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;600&family=Geist+Mono:wght@400;500&display=swap">
<style>{CSS}</style></head><body><div class="wrap">
<header style="display:flex;flex-direction:column;gap:.6rem">
<span class="eyebrow">GNWT-TM · Stage 1 → Stage 2 → Stage 3</span>
<h1>Kiến trúc GNWT-TM</h1>
<p class="lede">Hai twin không gọi nhau và không đọc hồ sơ của nhau: mọi thông tin đi qua kênh hội thoại chung. Mỗi twin kẹp giữa bộ xử lý vào và ra, nên twin nào cũng cắm được mà không sửa mã. Mục người thật đã trả lời thì kênh lấy thẳng từ hồ sơ; twin chỉ đoán mục thiếu, chọn lượt khi có L2 và thẩm định đối phương.</p>
</header>
<div class="diagram-container">{d.render()}</div>
</div></body></html>"""

here = Path(__file__).resolve().parent
(here / "gnwt_architecture.html").write_text(page, encoding="utf-8")
(here / "img").mkdir(exist_ok=True)
svg_css = CSS.split("*{box-sizing")[0] + CSS[CSS.index(".bg,.mask"):]
(here / "img" / "gnwt_architecture.svg").write_text(d.render(standalone_css=svg_css), encoding="utf-8")
print("written", here / "gnwt_architecture.html", "and img/*.svg")
