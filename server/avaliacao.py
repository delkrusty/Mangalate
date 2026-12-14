"""Scores translated rounds without a person looking first, and compares two rounds.

Runs on the PC (host Python, not inside the image) over folders written by
colab/batch.py with --diagnostics. It never calls an AI and never reads secrets.

    py avaliacao.py rodar --rodada base-1 [--gpu]       # runs the local corpus (teste/corpus.json)
    py avaliacao.py medir teste-curto/base-1             # writes avaliacao.json and avaliacao.md
    py avaliacao.py comparar teste-curto/base-1 teste-curto/base-2
    py avaliacao.py rodar --rodada ocr-1 --so-ocr        # stops after the OCR: no AI, no cleaning
    py avaliacao.py ocr teste-curto/ocr-1 [--antes teste-curto/ocr-0]   # OCR against teste/gabarito.json

The numbers point to the pages worth opening; they do not replace looking at them
(CLAUDE.md, quality priorities). Each metric maps to one priority:
  1 arte_longe     changed pixels far from any text region (art erased or smeared)
  2 restos         dark leftovers where the original letters were, inside a cleaned bubble
  3 fala_ingles    translated regions that stayed in English or came back empty
    fala_preservada  speech in a bubble or window left in the original
  5 letra_pequena  translations whose capitals are under 70% of the original capitals
"""
import argparse
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent

# Pixel difference (0-255, max over channels) that counts as a change; below it is
# PNG/colour noise from the engine's round trip.
CHANGE_LEVEL = 40
# Area kept around each text box, as a share of its own width/height on each side,
# plus a floor in pixels: the translation may be laid out over the whole bubble.
BOX_MARGIN_SHARE = 0.6
BOX_MARGIN_MIN_PX = 16
# A blob of change outside the protected area counts when it is at least this share of
# the page (0.05% of a 1000x1500 page is 750 px, about a 27x27 square).
FAR_BLOB_SHARE = 0.0005
# Grey-level standard deviation under which the original spot was flat background.
FLAT_ORIGINAL_STD = 12
# Luminance distance from the bubble background that counts as a leftover letter pixel.
LEFTOVER_LEVEL = 70
# Share of the original line area still dark after cleaning that flags a region.
LEFTOVER_SHARE = 0.02
# Translation capitals (about 0.7 of the font size) against the original capitals.
CAPS_PER_FONT_SIZE = 0.7
SMALL_LETTER_RATIO = 0.7
# Region backgrounds that are speech in a frame: leaving them in the original loses speech.
SPEECH_KINDS = {"interior", "janela", "tracos"}
CLEAN_KINDS = {"interior", "janela"}
# Words that only English uses; two of them in a translation mean it stayed in English.
ENGLISH_ONLY = set("""the you your you're i'm i'll i've don't can't won't it's that's what's
he's she's they're we're isn't aren't wasn't didn't doesn't is are was were been being have has
had will would should could this that these those what where when why who which with for from
and but not just all about there their them they she he his her him our we us my me it of to in
on at be do does did get got going gonna wanna yeah okay oh hey""".split())
ENGLISH_MIN_WORDS = 2
ENGLISH_MIN_SHARE = 0.3

STATUS_FAILED = {"translation_unusable_original_preserved", "blocked_original_preserved"}


def read_image(path):
    """cv2.imread fails on non-ASCII Windows paths; decode the bytes instead."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Imagem ilegível: {path}")
    return image


def letters(text):
    text = unicodedata.normalize("NFKD", str(text or "")).lower()
    return re.sub(r"[^a-z]", "", text)


def english_words(text):
    words = re.findall(r"[a-z']+", str(text or "").lower().replace("’", "'"))
    hits = sum(word in ENGLISH_ONLY for word in words)
    return hits, len(words)


def stayed_english(original, translation):
    """Empty, identical to the original (ignoring case and punctuation) or mostly English words."""
    source, target = letters(original), letters(translation)
    if not source:
        return False  # punctuation only ("...", "!?") has nothing to translate
    if not target:
        return True
    hits, total = english_words(translation)
    if source == target:
        return hits > 0  # "BLA", "HA HA" and names are the same in Portuguese

    return hits >= ENGLISH_MIN_WORDS and hits >= ENGLISH_MIN_SHARE * total


def strip_offset(strip, page):
    """Row where the page starts inside the diagnostic strip (seams borrow rows above)."""
    extra = strip.shape[0] - page.shape[0]
    if extra <= 0 or strip.shape[1] != page.shape[1]:
        return 0
    probes = [0, page.shape[0] // 2, page.shape[0] - 1]
    best, best_error = 0, None
    for offset in range(extra + 1):
        error = sum(float(np.abs(strip[offset + row].astype(int) - page[row].astype(int)).mean()) for row in probes)
        if best_error is None or error < best_error:
            best, best_error = offset, error
            if error == 0:
                break
    return best


def protected_area(shape, rows, offset):
    """Text boxes grown by their margin, in page coordinates."""
    height, width = shape[:2]
    area = np.zeros((height, width), np.uint8)
    for row in rows:
        x0, y0, x1, y1 = row["caixa"]
        y0, y1 = y0 - offset, y1 - offset
        grow_x = max(BOX_MARGIN_MIN_PX, int((x1 - x0) * BOX_MARGIN_SHARE))
        grow_y = max(BOX_MARGIN_MIN_PX, int((y1 - y0) * BOX_MARGIN_SHARE))
        x0, x1 = max(0, x0 - grow_x), min(width, x1 + grow_x)
        y0, y1 = max(0, y0 - grow_y), min(height, y1 + grow_y)
        if x1 > x0 and y1 > y0:
            area[y0:y1, x0:x1] = 1
    return area


def far_changes(original, translated, rows, offset):
    """Blobs of change outside every protected box: (blob count, largest blob share of the page, boxes)."""
    if original.shape != translated.shape:
        return {"manchas": 1, "maior": 1.0, "caixas": []}
    delta = np.abs(original.astype(np.int16) - translated.astype(np.int16)).max(axis=2)
    changed = (delta > CHANGE_LEVEL).astype(np.uint8)
    changed[protected_area(original.shape, rows, offset) > 0] = 0
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
    page_area = changed.shape[0] * changed.shape[1]
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    def had_art(stat):
        # Text drawn over flat background (a translation moved into empty black or white) is
        # not lost art; erased art is a change where the original had lines or tone.
        x, y, w, h = stat[:4]
        return float(gray[y:y + h, x:x + w].std()) > FLAT_ORIGINAL_STD

    blobs = [stats[i] for i in range(1, count)
             if stats[i][cv2.CC_STAT_AREA] >= FAR_BLOB_SHARE * page_area and had_art(stats[i])]
    largest = max((b[cv2.CC_STAT_AREA] for b in blobs), default=0)
    boxes = [[int(b[0]), int(b[1]), int(b[0] + b[2]), int(b[1] + b[3])] for b in blobs]
    return {"manchas": len(blobs), "maior": round(largest / page_area, 5), "caixas": boxes[:10]}


def leftover_share(clean, row):
    """Share of the original line area that is still far from the bubble background after cleaning."""
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, np.uint8)
    for quad in row.get("linhas") or []:
        cv2.fillPoly(mask, [np.array(quad, np.int32)], 1)
    x0, y0, x1, y1 = (max(0, v) for v in row["caixa"])
    inside = mask[y0:y1, x0:x1] > 0
    if inside.sum() < 20:
        return 0.0
    patch = gray[y0:y1, x0:x1].astype(np.int16)
    # Row by row: system windows and coloured panels fade from top to bottom, and a single
    # median turns the gradient itself into "leftovers".
    background = np.median(patch, axis=1, keepdims=True)
    inside_rows = np.broadcast_to(background, patch.shape)[inside]
    return float(np.mean(np.abs(patch[inside] - inside_rows) > LEFTOVER_LEVEL))


def score_page(run, entry):
    """Metrics of one page of a round."""
    name = entry["page"]
    page = {"pagina": name, "estado": entry.get("status"), "segundos": entry.get("seconds"),
            "regioes": len(entry.get("regions") or [])}
    if entry.get("status") in STATUS_FAILED:
        page["falhou"] = True
        return page
    page["fala_ingles"] = [pair.get("original", "") for pair in entry.get("regions") or []
                           if stayed_english(pair.get("original"), pair.get("translation"))]
    folder = run / "diagnostico" / Path(name).stem
    rows_path = folder / "regioes.json"
    if not rows_path.exists():
        page["sem_diagnostico"] = True
        return page
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    kind = lambda row: (row.get("fundo") or {}).get("kind") if isinstance(row.get("fundo"), dict) else None
    page["fala_preservada"] = [row["ocr"] for row in rows
                               if row["estado"] == "original_preservada" and kind(row) in SPEECH_KINDS]
    page["arte_preservada"] = sum(row["estado"] == "original_preservada" and kind(row) == "art" for row in rows)
    original = read_image(run / "originals" / name)
    translated = read_image(run / "translated" / name)
    strip_path = folder / "1-original.png"
    offset = strip_offset(read_image(strip_path), original) if strip_path.exists() else 0
    page["arte_longe"] = far_changes(original, translated, rows, offset)
    clean_path = folder / "5-limpa.png"
    restos = []
    if clean_path.exists():
        clean = read_image(clean_path)
        for row in rows:
            if row["estado"] == "traduzida" and kind(row) in CLEAN_KINDS:
                share = leftover_share(clean, row)
                if share > LEFTOVER_SHARE:
                    restos.append({"regiao": row["regiao"], "parte": round(share, 3)})
    page["restos"] = restos
    small = []
    for row in rows:
        size = row.get("letra") or {}
        if row["estado"] == "traduzida" and size.get("tamanho") and size.get("original"):
            ratio = CAPS_PER_FONT_SIZE * size["tamanho"] / size["original"]
            if ratio < SMALL_LETTER_RATIO:
                small.append({"regiao": row["regiao"], "razao": round(ratio, 2)})
    page["letra_pequena"] = small
    return page


def problems(page):
    """Counts per metric, in priority order; the page's weight in the summary."""
    if page.get("falhou"):
        return {"falhou": 1}
    far = page.get("arte_longe") or {}
    return {"arte_longe": far.get("manchas", 0), "restos": len(page.get("restos") or []),
            "fala_ingles": len(page.get("fala_ingles") or []),
            "fala_preservada": len(page.get("fala_preservada") or []),
            "letra_pequena": len(page.get("letra_pequena") or [])}


METRICS = ("falhou", "arte_longe", "restos", "fala_ingles", "fala_preservada", "letra_pequena")


def find_runs(root):
    """Every folder under root that has a review.json (one per batch.py output)."""
    root = Path(root)
    return sorted({path.parent for path in root.rglob("review.json")}, key=lambda p: str(p))


def measure(root):
    root = Path(root)
    result = {"rodada": root.name, "trechos": {}}
    for run in find_runs(root):
        entries = json.loads((run / "review.json").read_text(encoding="utf-8"))
        key = run.relative_to(root).as_posix() if run != root else "."
        result["trechos"][key] = [score_page(run, entry) for entry in entries]
    totals = dict.fromkeys(METRICS, 0)
    pages = 0
    for scored in result["trechos"].values():
        for page in scored:
            pages += 1
            for metric, value in problems(page).items():
                totals[metric] += value
    result["total"] = {"paginas": pages, **totals}
    return result


def summary_md(result):
    lines = [f"# Avaliação automática: {result['rodada']}", "",
             "Números para achar as páginas a abrir; o veredito continua sendo olhar a página.", "",
             "| Trecho | Páginas | " + " | ".join(METRICS) + " |", "|---|---" + "|---" * len(METRICS) + "|"]
    for key, scored in result["trechos"].items():
        sums = dict.fromkeys(METRICS, 0)
        for page in scored:
            for metric, value in problems(page).items():
                sums[metric] += value
        lines.append(f"| {key} | {len(scored)} | " + " | ".join(str(sums[m]) for m in METRICS) + " |")
    total = result["total"]
    lines.append(f"| **total** | {total['paginas']} | " + " | ".join(str(total[m]) for m in METRICS) + " |")
    lines += ["", "## Páginas com problema", ""]
    for key, scored in result["trechos"].items():
        for page in scored:
            found = {m: v for m, v in problems(page).items() if v}
            if found:
                lines.append(f"- {key}/{page['pagina']}: " + ", ".join(f"{m} {v}" for m, v in found.items()))
    return "\n".join(lines) + "\n"


def page_changed(before_run, after_run, name):
    """Share of the page whose translated pixels differ between two rounds."""
    try:
        a, b = read_image(before_run / "translated" / name), read_image(after_run / "translated" / name)
    except (ValueError, OSError):
        return None
    if a.shape != b.shape:
        return 1.0
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return round(float(np.mean(delta > CHANGE_LEVEL)), 4)


def compare(before_root, after_root):
    before_root, after_root = Path(before_root), Path(after_root)
    before, after = measure(before_root), measure(after_root)
    rows, worse, better = [], [], []
    # Totals only over the pages both rounds have, so a missing stretch is not a gain.
    totals_before, totals_after = dict.fromkeys(("paginas",) + METRICS, 0), dict.fromkeys(("paginas",) + METRICS, 0)
    for key, pages in after["trechos"].items():
        old = {page["pagina"]: page for page in before["trechos"].get(key, [])}
        for page in pages:
            if page["pagina"] not in old:
                continue
            a, b = problems(old[page["pagina"]]), problems(page)
            for totals, counts in ((totals_before, a), (totals_after, b)):
                totals["paginas"] += 1
                for metric, value in counts.items():
                    totals[metric] += value
            delta = {m: b.get(m, 0) - a.get(m, 0) for m in METRICS if b.get(m, 0) != a.get(m, 0)}
            moved = page_changed(before_root / key, after_root / key, page["pagina"])
            label = f"{key}/{page['pagina']}"
            rows.append({"pagina": label, "mudou": moved, "delta": delta})
            if any(v > 0 for v in delta.values()):
                worse.append(label)
            elif delta:
                better.append(label)
    return {"antes": totals_before, "depois": totals_after, "paginas": rows,
            "piorou": worse, "melhorou": better,
            "faltando": sorted(set(before["trechos"]) - set(after["trechos"]))}


def compare_md(diff, before_name, after_name):
    lines = [f"# {before_name} → {after_name}", "", "| Métrica | Antes | Depois |", "|---|---|---|"]
    for metric in ("paginas",) + METRICS:
        lines.append(f"| {metric} | {diff['antes'].get(metric, 0)} | {diff['depois'].get(metric, 0)} |")
    changed = [row for row in diff["paginas"] if row["mudou"]]
    lines += ["", f"Páginas com pixels diferentes: {len(changed)} de {len(diff['paginas'])} (abra todas).", ""]
    for row in changed:
        delta = ", ".join(f"{m} {v:+d}" for m, v in row["delta"].items()) or "métricas iguais"
        lines.append(f"- {row['pagina']}: {row['mudou']:.1%} da página; {delta}")
    if diff["piorou"]:
        lines += ["", "**Pioraram em alguma métrica:** " + ", ".join(diff["piorou"])]
    if diff["faltando"]:
        lines += ["", "**Trechos que não rodaram depois:** " + ", ".join(diff["faltando"])]
    return "\n".join(lines) + "\n"


# OCR against the answer key --------------------------------------------------
# teste/gabarito.json (only on the PC, never in git) holds the English text of every page of
# the corpus, read by eye, each with its box in page coordinates and its kind.

# A region belongs to a key entry when they share this much of the smaller of the two boxes.
KEY_MATCH_SHARE = 0.5
# A key entry split into this many regions or fewer is read in the order that fits it best
# (the order is the merge's business, not the OCR's); more are read top to bottom.
KEY_MAX_ORDERED = 5
# Kinds of key text whose loss leaves the reader without something written on the page;
# sound effects ("som") stay as drawn by design.
KEY_SPEECH_KINDS = ("balao", "legenda", "arte", "nota")
# Text the engine is not asked to read (Japanese left in a scan): its regions are not extras.
KEY_SKIPPED_KINDS = ("japones",)
# Entries with the most letter errors listed in ocr.md.
KEY_WORST_LISTED = 30
# Size bands of the original letters, by the height of their capitals in px (the regions'
# letra.original): the OCR scales each line to 48 px, so a small letter is blown up more than
# twice, and the large ones are titles, shouts and system windows.
KEY_LETTER_SMALL = 14    # px: below this, small
KEY_LETTER_LARGE = 24    # px: from this up, large; medium in between
KEY_LETTER_BANDS = ("pequena", "media", "grande")
# An entry with no measured letters (lost, joined, or left on the art, which is not lettered)
# gets the height its key box suggests: capitals of about this times the square root of the box
# area per letter (corpus base: half the measured entries between 0.71 and 0.83).
KEY_LETTER_FROM_BOX = 0.77


def ocr_normal(text):
    """Upper-case words of letters and digits: punctuation, apostrophes, accents and the hyphen
    that breaks a word across two lines are not reading errors."""
    text = unicodedata.normalize("NFKD", str(text or "")).replace("’", "'")
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).upper().replace("'", "")
    text = re.sub(r"-\s+", "", text)
    return " ".join(re.sub(r"[^A-Z0-9]+", " ", text).split())


def edit_distance(a, b):
    """Levenshtein distance between two sequences (strings, or lists of words)."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def word_changes(key_words, read_words):
    """Aligned word differences, as (key word, read word) pairs; "" stands for a missing word."""
    rows, cols = len(key_words), len(read_words)
    cost = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        for j in range(cols + 1):
            if i == 0 or j == 0:
                cost[i][j] = i + j
            else:
                cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1,
                                 cost[i - 1][j - 1] + (key_words[i - 1] != read_words[j - 1]))
    changes, i, j = [], rows, cols
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (key_words[i - 1] != read_words[j - 1]):
            if key_words[i - 1] != read_words[j - 1]:
                changes.append((key_words[i - 1], read_words[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            changes.append((key_words[i - 1], ""))
            i -= 1
        else:
            changes.append(("", read_words[j - 1]))
            j -= 1
    return changes[::-1]


def box_share(a, b):
    """Area two boxes have in common, over the area of the smaller one."""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    if width <= 0 or height <= 0 or smaller <= 0:
        return 0.0
    return width * height / smaller


def match_key(entries, boxes):
    """({entry index: [region indexes]}, [region indexes no entry owns]); each region goes to
    the entry it shares the most with, a tie to the entry closest to its own size."""
    owned, extras = {i: [] for i in range(len(entries))}, []
    for r, box in enumerate(boxes):
        area = max(1, (box[2] - box[0]) * (box[3] - box[1]))

        def fit(i):
            entry = entries[i]["caixa"]
            other = max(1, (entry[2] - entry[0]) * (entry[3] - entry[1]))
            return box_share(box, entry), -abs(np.log(area / other))
        best = max(range(len(entries)), key=fit, default=None)
        if best is None or fit(best)[0] < KEY_MATCH_SHARE:
            extras.append(r)
        else:
            owned[best].append(r)
    return owned, extras


def best_reading(key, texts, boxes):
    """The regions' text joined in the order closest to the key."""
    from itertools import permutations
    if len(texts) > KEY_MAX_ORDERED:
        order = sorted(range(len(texts)), key=lambda k: (boxes[k][1], boxes[k][0]))
        return " ".join(texts[k] for k in order)
    target = key.replace(" ", "")
    return min((" ".join(texts[k] for k in order) for order in permutations(range(len(texts)))),
               key=lambda joined: edit_distance(target, joined.replace(" ", "")))


def entry_letter(entry, regions):
    """(height of the entry's capitals in px, "medida" or "estimada"): the median letra.original
    of its regions, else KEY_LETTER_FROM_BOX from its key box."""
    measured = [float(r["letra"]["original"]) for r in regions
                if isinstance(r.get("letra"), dict) and r["letra"].get("original")]
    if measured:
        return round(float(np.median(measured)), 1), "medida"
    letters = max(1, len(ocr_normal(entry["texto"]).replace(" ", "")))
    box = entry["caixa"]
    area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    return round(KEY_LETTER_FROM_BOX * float(np.sqrt(area / letters)), 1), "estimada"


def letter_band(height):
    if height < KEY_LETTER_SMALL:
        return "pequena"
    return "grande" if height >= KEY_LETTER_LARGE else "media"


def score_ocr_page(entries, rows, offset, field):
    """Each key entry of a page against the regions that cover it."""
    boxes = [[r["caixa"][0], r["caixa"][1] - offset, r["caixa"][2], r["caixa"][3] - offset] for r in rows]
    texts = [ocr_normal(r.get(field) if r.get(field) is not None else r.get("ocr")) for r in rows]
    owned, extras = match_key(entries, boxes)
    scored = []
    for i, entry in enumerate(entries):
        key, kind = ocr_normal(entry["texto"]), entry.get("tipo")
        if kind in KEY_SKIPPED_KINDS or not key:
            continue
        item = {"texto": entry["texto"], "tipo": kind}
        item["letra"], item["letra_fonte"] = entry_letter(entry, [rows[k] for k in owned[i]])
        item["tamanho"] = letter_band(item["letra"])
        if entry.get("duvida"):
            item["duvida"] = True
        if not owned[i]:
            # Read inside a region that went to another entry: joined to it, not lost.
            item["estado"] = "juntada" if any(box_share(b, entry["caixa"]) >= KEY_MATCH_SHARE
                                              for b in boxes) else "perdida"
            scored.append(item)
            continue
        read = best_reading(key, [texts[k] for k in owned[i]], [boxes[k] for k in owned[i]])
        changes = word_changes(key.split(), read.split())
        item.update(estado="lida", leitura=read, regioes=[rows[k]["regiao"] for k in owned[i]],
                    letras=len(key.replace(" ", "")),
                    erros_letras=edit_distance(key.replace(" ", ""), read.replace(" ", "")),
                    palavras=len(key.split()), erros_palavras=edit_distance(key.split(), read.split()),
                    trocas=[list(pair) for pair in changes])
        scored.append(item)
    loose = [{"regiao": rows[k]["regiao"], "texto": texts[k]} for k in extras if texts[k]]
    return scored, loose


def ocr_totals(items, loose=0):
    read = [x for x in items if x.get("estado") == "lida"]
    letters, words = sum(x["letras"] for x in read), sum(x["palavras"] for x in read)
    letter_errors, word_errors = sum(x["erros_letras"] for x in read), sum(x["erros_palavras"] for x in read)
    speech = [x for x in items if x.get("tipo") in KEY_SPEECH_KINDS]
    return {"falas": len(items), "lidas": len(read), "letras": letters, "erros_letras": letter_errors,
            "cer": round(letter_errors / letters, 4) if letters else None,
            "palavras": words, "erros_palavras": word_errors,
            "wer": round(word_errors / words, 4) if words else None,
            "falas_com_erro": sum(x["erros_palavras"] > 0 for x in read),
            "perdidas": sum(x.get("estado") == "perdida" for x in speech),
            "juntadas": sum(x.get("estado") == "juntada" for x in items), "fora_do_gabarito": loose}


def default_key(root):
    """teste/gabarito.json next to the teste-curto/ folder that holds the round."""
    return Path(root).resolve().parents[1] / "teste" / "gabarito.json"


def score_ocr(root, key_path=None, field=None):
    """The OCR of every page of a round (diagnostico/*/regioes.json) against the answer key."""
    root = Path(root)
    key_path = Path(key_path) if key_path else default_key(root)
    key = json.loads(key_path.read_text(encoding="utf-8"))["paginas"]
    runs = find_runs(root)
    pages_rows = []
    for run in runs:
        stretch = run.relative_to(root).as_posix() if run != root else "."
        for rows_path in sorted((run / "diagnostico").glob("*/regioes.json")):
            pages_rows.append((run, stretch, rows_path.parent, json.loads(rows_path.read_text(encoding="utf-8"))))
    if field is None:
        # "texto" (what went to the AI, after the OCR word fixes) only in rounds that saved it.
        field = "texto" if pages_rows and all("texto" in r for *_, rows in pages_rows for r in rows) else "ocr"
    result = {"rodada": root.name, "campo": field, "gabarito": str(key_path), "trechos": {}, "paginas": {},
              "sem_gabarito": [], "sem_rodada": []}
    seen = set()
    for run, stretch, folder, rows in pages_rows:
        name = f"{stretch}/{folder.name}"
        if name not in key:
            result["sem_gabarito"].append(name)
            continue
        seen.add(name)
        offset = 0
        strip, page = folder / "1-original.png", run / "originals" / f"{folder.name}.png"
        if strip.exists() and page.exists():
            offset = strip_offset(read_image(strip), read_image(page))
        scored, loose = score_ocr_page(key[name], rows, offset, field)
        result["paginas"][name] = {"falas": scored, "fora_do_gabarito": loose}
    stretches = sorted({name.rsplit("/", 1)[0] for name in seen})
    result["sem_rodada"] = sorted(name for name in key if name.rsplit("/", 1)[0] in stretches and name not in seen)
    for stretch in stretches:
        pages = [p for name, p in result["paginas"].items() if name.rsplit("/", 1)[0] == stretch]
        result["trechos"][stretch] = ocr_totals([x for p in pages for x in p["falas"]],
                                               sum(len(p["fora_do_gabarito"]) for p in pages))
    every = [x for p in result["paginas"].values() for x in p["falas"]]
    kinds = sorted({x["tipo"] for x in every})
    result["tipos"] = {kind: ocr_totals([x for x in every if x["tipo"] == kind]) for kind in kinds}
    result["tamanhos"] = {band: ocr_totals([x for x in every if x.get("tamanho") == band]) for band in KEY_LETTER_BANDS}
    result["total"] = ocr_totals(every, sum(len(p["fora_do_gabarito"]) for p in result["paginas"].values()))
    return result


def percent(value):
    return "–" if value is None else f"{value:.1%}"


OCR_COLUMNS = "| Falas | Lidas | Letras erradas | Palavras erradas | Falas com erro | Perdidas | Juntadas |"


def ocr_row(name, totals, extra=True):
    row = (f"| {name} | {totals['falas']} | {totals['lidas']} | {percent(totals['cer'])} ({totals['erros_letras']}) | "
           f"{percent(totals['wer'])} ({totals['erros_palavras']}) | {totals['falas_com_erro']} | "
           f"{totals['perdidas']} | {totals['juntadas']} |")
    return row + (f" {totals['fora_do_gabarito']} |" if extra else "")


def band_label(band):
    return {"pequena": f"pequena (< {KEY_LETTER_SMALL} px)",
            "media": f"média ({KEY_LETTER_SMALL} a {KEY_LETTER_LARGE} px)",
            "grande": f"grande (≥ {KEY_LETTER_LARGE} px)"}[band]


def ocr_md(result):
    field = {"ocr": "texto lido (campo ocr das regiões)",
             "texto": "texto que vai para a IA (campo texto, depois das correções de palavras)"}[result["campo"]]
    lines = [f"# OCR contra o gabarito: {result['rodada']}", "",
             f"Campo medido: {field}. Letras sem contar espaços; maiúsculas, pontuação e apóstrofos não contam.", "",
             "## Por trecho", "", "| Trecho " + OCR_COLUMNS + " Regiões fora do gabarito |",
             "|---" * 9 + "|"]
    lines += [ocr_row(name, totals) for name, totals in result["trechos"].items()]
    lines += [ocr_row("**total**", result["total"]), "", "## Por tipo de texto", "",
              "| Tipo " + OCR_COLUMNS, "|---" * 8 + "|"]
    lines += [ocr_row(name, totals, extra=False) for name, totals in result["tipos"].items()]
    if result.get("tamanhos"):
        lines += ["", "## Por tamanho da letra", "",
                  "Altura das maiúsculas do original (`letra.original` das regiões). Sem medida (fala perdida, "
                  "juntada ou deixada na arte), a altura é estimada pela caixa do gabarito.", "",
                  "| Letra " + OCR_COLUMNS, "|---" * 8 + "|"]
        lines += [ocr_row(band_label(band), totals, extra=False) for band, totals in result["tamanhos"].items()]
    from collections import Counter
    pairs = Counter((key, read) for page in result["paginas"].values() for x in page["falas"]
                    for key, read in x.get("trocas", []))
    lines += ["", "## Palavras trocadas (gabarito → leitura)", ""]
    lines += [f"- {key or '∅'} → {read or '∅'}" + (f" ({count}x)" if count > 1 else "")
              for (key, read), count in pairs.most_common()]
    worst = sorted(((name, x) for name, page in result["paginas"].items() for x in page["falas"]
                    if x.get("erros_letras")), key=lambda item: -item[1]["erros_letras"])
    lines += ["", f"## Falas com mais letras erradas (até {KEY_WORST_LISTED})", ""]
    lines += [f"- {name}: {x['erros_letras']} — gabarito «{ocr_normal(x['texto'])}» / leitura «{x['leitura']}»"
              for name, x in worst[:KEY_WORST_LISTED]]
    lost = [(name, x) for name, page in result["paginas"].items() for x in page["falas"] if x["estado"] != "lida"]
    lines += ["", "## Perdidas e juntadas", ""]
    lines += [f"- {name} ({x['tipo']}, {x['estado']}, letra ~{x['letra']:.0f} px): {x['texto']}"
              if x.get("letra") is not None else f"- {name} ({x['tipo']}, {x['estado']}): {x['texto']}"
              for name, x in lost]
    loose = [(name, item) for name, page in result["paginas"].items() for item in page["fora_do_gabarito"]]
    lines += ["", "## Regiões fora do gabarito", ""]
    lines += [f"- {name} #{item['regiao']}: {item['texto']}" for name, item in loose]
    for label, names in (("Páginas sem gabarito", result["sem_gabarito"]),
                         ("Páginas do gabarito que a rodada não tem", result["sem_rodada"])):
        if names:
            lines += ["", f"**{label}:** " + ", ".join(names)]
    return "\n".join(lines) + "\n"


def compare_ocr(before, after):
    """Totals over the stretches both rounds have, and each entry whose reading changed."""
    shared = [name for name in after["trechos"] if name in before["trechos"]]
    rows = [(name, before["trechos"][name], after["trechos"][name]) for name in shared]
    changed = []
    for name, page in after["paginas"].items():
        old = before["paginas"].get(name)
        if not old:
            continue
        for b, a in zip(old["falas"], page["falas"]):
            if b.get("leitura") != a.get("leitura") or b["estado"] != a["estado"]:
                delta = a.get("erros_letras", 0) - b.get("erros_letras", 0)
                changed.append({"pagina": name, "texto": a["texto"], "antes": b.get("leitura", b["estado"]),
                                "depois": a.get("leitura", a["estado"]), "delta": delta,
                                "estado": [b["estado"], a["estado"]]})
    sizes = [(band, before["tamanhos"][band], after["tamanhos"][band]) for band in KEY_LETTER_BANDS
             if band in before.get("tamanhos", {}) and band in after.get("tamanhos", {})]
    return {"trechos": rows, "tamanhos": sizes, "mudaram": changed,
            "piorou": [c for c in changed if c["delta"] > 0 or c["estado"] == ["lida", "perdida"]]}


def compare_ocr_md(diff, before_name, after_name):
    lines = [f"# OCR: {before_name} → {after_name}", "",
             "| Trecho | Letras erradas antes | depois | Palavras erradas antes | depois | Perdidas antes | depois |",
             "|---" * 7 + "|"]
    for name, b, a in diff["trechos"]:
        lines.append(f"| {name} | {percent(b['cer'])} ({b['erros_letras']}) | {percent(a['cer'])} ({a['erros_letras']}) | "
                     f"{percent(b['wer'])} ({b['erros_palavras']}) | {percent(a['wer'])} ({a['erros_palavras']}) | "
                     f"{b['perdidas']} | {a['perdidas']} |")
    for band, b, a in diff.get("tamanhos", []):
        lines.append(f"| letra {band_label(band)} | {percent(b['cer'])} ({b['erros_letras']}) | "
                     f"{percent(a['cer'])} ({a['erros_letras']}) | {percent(b['wer'])} ({b['erros_palavras']}) | "
                     f"{percent(a['wer'])} ({a['erros_palavras']}) | {b['perdidas']} | {a['perdidas']} |")
    lines += ["", f"Falas cuja leitura mudou: {len(diff['mudaram'])}", ""]
    for c in sorted(diff["mudaram"], key=lambda c: c["delta"]):
        lines.append(f"- {c['pagina']} ({c['delta']:+d} letras): «{ocr_normal(c['texto'])}»: «{c['antes']}» → «{c['depois']}»")
    if diff["piorou"]:
        lines += ["", f"**Pioraram: {len(diff['piorou'])}**"]
    return "\n".join(lines) + "\n"


def write_ocr(root, key_path=None, field=None, before=None):
    root = Path(root)
    result = score_ocr(root, key_path, field)
    (root / "ocr.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    text = ocr_md(result)
    (root / "ocr.md").write_text(text, encoding="utf-8")
    print(text.split("## Palavras")[0])
    print(f"Detalhes em {root / 'ocr.md'}")
    if before:
        old = score_ocr(before, key_path, field or result["campo"])
        diff = compare_ocr(old, result)
        text = compare_ocr_md(diff, Path(before).name, root.name)
        (root / "ocr-comparacao.md").write_text(text, encoding="utf-8")
        print(text)
        return 1 if diff["piorou"] else 0
    return 0


def image_override(service, image):
    """Compose file that runs the round on another image (a commit built with --imagem), so the
    server the app uses keeps running its own version."""
    if not re.fullmatch(r"[\w.\-/]+:[\w.\-]+", image):
        raise ValueError(f"Nome de imagem inválido: {image}")
    return f"services:\n  {service}:\n    image: {image}\n"


def corpus_commands(corpus, round_name, gpu=False, workdir=HERE, override=None, ocr_only=False):
    """One docker command per corpus entry, the same as CLAUDE.md's test round; ocr_only stops
    each page after the OCR (no AI, cleaning or lettering) to score it with `ocr`."""
    service, profile = ("translator-gpu", "gpu") if gpu else ("translator-cpu", "cpu")
    compose = ["docker", "compose"]
    if override:
        compose += ["-f", str(Path(workdir) / "docker-compose.yml"), "-f", str(override)]
    commands = []
    for item in corpus:
        output = f"/work/teste-curto/{round_name}/{item['id']}"
        command = compose + ["--profile", profile, "run", "--rm", "-v", f"{workdir}:/work", service,
                   "/mangalate/batch.py", "--input", f"/work/teste/{item['capitulo']}", "--pages", str(item["paginas"]),
                   "--work", item.get("obra") or item["id"], "--output", output, "--profile", "byok",
                   "--speed", item.get("speed", "fast"), "--diagnostics"]
        if not item.get("memoria"):
            # The work's memory changes between rounds (it learns from each one), so two rounds
            # of the same corpus are only comparable without it.
            command.append("--no-memory")
        if item.get("art_text"):
            command += ["--art-text", item["art_text"]]
        if gpu:
            command.append("--gpu")
        if ocr_only:
            command.append("--ocr-only")
        commands.append((item, command))
    return commands


def load_corpus(path):
    corpus = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [item["id"] for item in corpus]
    if len(ids) != len(set(ids)):
        raise ValueError("Cada trecho do corpus precisa de um id único.")
    for item in corpus:
        if not re.fullmatch(r"[\w.-]+", item["id"]) or "/" in item["capitulo"] or "\\" in item["capitulo"]:
            raise ValueError(f"id ou capítulo inválido: {item['id']}")
    return corpus


def run_corpus(args):
    corpus = load_corpus(args.corpus or Path(args.servidor) / "teste" / "corpus.json")
    if args.only:
        wanted = set(args.only.split(","))
        corpus = [item for item in corpus if item["id"] in wanted]
    server = Path(args.servidor).resolve()
    target = server / "teste-curto" / args.rodada
    target.mkdir(parents=True, exist_ok=True)
    override = None
    if args.imagem:
        override = target / "compose-imagem.yml"
        override.write_text(image_override("translator-gpu" if args.gpu else "translator-cpu", args.imagem),
                            encoding="utf-8")
    for item, command in corpus_commands(corpus, args.rodada, args.gpu, server, override, args.so_ocr):
        if (target / item["id"] / "review.json").exists():
            print(f"{item['id']}: já rodado, pulando.")
            continue
        print(f"{item['id']} ({item.get('estilo', '')}): páginas {item['paginas']}", flush=True)
        with (target / f"{item['id']}.log").open("w", encoding="utf-8") as log:
            code = subprocess.call(command, cwd=server, stdout=log, stderr=subprocess.STDOUT)
        if code:
            print(f"  terminou com código {code}; veja {item['id']}.log", flush=True)
    if args.so_ocr:
        key = server / "teste" / "gabarito.json"
        if key.exists():
            write_ocr(target, key)
        else:
            print(f"Sem gabarito em {key}: a rodada ficou em {target}.")
        return
    write_measure(target)


def write_measure(root):
    root = Path(root)
    result = measure(root)
    (root / "avaliacao.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (root / "avaliacao.md").write_text(summary_md(result), encoding="utf-8")
    print(summary_md(result).split("## Páginas")[0])
    print(f"Detalhes em {root / 'avaliacao.md'}")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("rodar", help="Roda o corpus local e mede")
    run.add_argument("--rodada", required=True)
    run.add_argument("--servidor", default=str(HERE),
                     help="Pasta server/ com teste/, teste-curto/, .env e secrets/ (padrão: esta)")
    run.add_argument("--corpus", help="Padrão: <servidor>/teste/corpus.json")
    run.add_argument("--imagem", help="Roda com esta imagem (ex.: mangalate-translator-cpu:base), sem trocar o servidor do app")
    run.add_argument("--only", help="Só estes ids, separados por vírgula")
    run.add_argument("--gpu", action="store_true")
    run.add_argument("--so-ocr", action="store_true",
                     help="Para cada página depois do OCR (sem IA, limpeza nem desenho) e dá a nota do OCR")
    meas = sub.add_parser("medir", help="Mede uma rodada que já existe")
    meas.add_argument("pasta")
    comp = sub.add_parser("comparar", help="Compara duas rodadas do mesmo corpus")
    comp.add_argument("antes")
    comp.add_argument("depois")
    ocr = sub.add_parser("ocr", help="Nota do OCR de uma rodada contra o gabarito (teste/gabarito.json)")
    ocr.add_argument("pasta")
    ocr.add_argument("--gabarito", help="Padrão: teste/gabarito.json ao lado de teste-curto/")
    ocr.add_argument("--campo", choices=("ocr", "texto"),
                     help="ocr: texto lido; texto: o que vai para a IA (padrão: texto, se a rodada tiver)")
    ocr.add_argument("--antes", help="Outra rodada, para a tabela antes e depois")
    args = parser.parse_args(argv)
    if args.command == "rodar":
        run_corpus(args)
    elif args.command == "medir":
        write_measure(args.pasta)
    elif args.command == "ocr":
        return write_ocr(args.pasta, args.gabarito, args.campo, args.antes)
    else:
        diff = compare(args.antes, args.depois)
        text = compare_md(diff, Path(args.antes).name, Path(args.depois).name)
        (Path(args.depois) / "comparacao.md").write_text(text, encoding="utf-8")
        print(text)
        return 1 if diff["piorou"] else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
