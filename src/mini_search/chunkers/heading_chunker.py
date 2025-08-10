import re

HEADING_NUM_RE = re.compile(r"^\s*\d+(\.\d+)*([a-z])?\s+.+$")

def looks_like_heading(line: str) -> bool:
    s = line.strip()
    if not s: return False
    is_short = len(s) <= 90
    is_numbered = bool(HEADING_NUM_RE.match(s))
    is_title_case = s[:1].isupper() and sum(w[:1].isupper() for w in s.split()) >= 2
    return is_short and (is_numbered or is_title_case)

def simple_tokenize(text: str):
    return re.findall(r"[A-Za-z0-9']+", text.lower())

def split_by_headings(full_text: str):
    """Return list[(title, content)] using simple heading heuristic."""
    lines = full_text.splitlines()
    sections = []
    cur_title = "Untitled Section"
    cur_lines = []
    for line in lines:
        if looks_like_heading(line):
            if cur_lines:
                content = "\n".join(cur_lines).strip()
                if content:
                    sections.append((cur_title, content))
            cur_title = line.strip()
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_lines:
        content = "\n".join(cur_lines).strip()
        if content:
            sections.append((cur_title, content))
    return sections

def window_long_sections(sections, target_tokens=180, overlap=30):
    """Split long sections into ~target_tokens windows (deterministic IDs later)."""
    out = []
    for title, content in sections:
        toks = simple_tokenize(content)
        if len(toks) <= target_tokens * 1.5:
            out.append((title, content, None))
            continue
        i = 0; w = 0
        while i < len(toks):
            win = toks[i:i+target_tokens]
            if not win: break
            out.append((title, " ".join(win), w))
            w += 1
            i += max(1, target_tokens - overlap)
    return out
