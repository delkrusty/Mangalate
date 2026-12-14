# SPDX-License-Identifier: GPL-3.0-only
"""Mangalate adaptations of the separately executed GPL engine, 2026-10-13.

Based on NLLBTranslator at:
https://github.com/zyddnys/manga-image-translator/blob/d6de6ab62a7be6afc0d07a3184149cdefbcd32f2/manga_translator/translators/nllb.py
Retains GPL-3.0 licensing. No warranty; upstream LICENSE is in the Docker source tree.
"""
import os


def translate_nllb_batch(self, from_lang, to_lang, queries):
    import torch
    self.tokenizer.src_lang = from_lang
    encoded = self.tokenizer(queries, return_tensors="pt", padding=True,
                             truncation=True, max_length=512)
    encoded = {key: value.to(self.device) for key, value in encoded.items()}
    # lang_code_to_id was removed from current Transformers tokenizers.
    target_id = self.tokenizer.convert_tokens_to_ids(to_lang)
    if target_id is None or target_id == self.tokenizer.unk_token_id:
        raise ValueError("Unsupported NLLB target language")
    with torch.no_grad():
        generated = self.model.generate(**encoded, forced_bos_token_id=target_id,
                                        max_length=512, num_beams=5)
    result = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
    unchanged = sum(a.strip().lower() == b.strip().lower() for a, b in zip(queries, result))
    print(f"NLLB: source={from_lang} target={to_lang} rows={len(queries)} unchanged={unchanged}", flush=True)
    if len(result) != len(queries) or any(not text.strip() for text in result):
        raise ValueError("NLLB returned incomplete translations")
    return result


async def load_nllb(self, from_lang, to_lang, device):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    self.device = device if device == "cpu" or ":" in device else device + ":0"
    # Use the same directory as upstream's explicit download/cache check.
    self.tokenizer = AutoTokenizer.from_pretrained(self._TRANSLATOR_MODEL,
                                                   cache_dir=self._MODEL_SUB_DIR)
    self.model = AutoModelForSeq2SeqLM.from_pretrained(self._TRANSLATOR_MODEL,
                                                      cache_dir=self._MODEL_SUB_DIR)
    self.model = self.model.to(self.device)
    self.model.eval()


async def infer_nllb(self, from_lang, to_lang, queries):
    if from_lang == "auto":
        if not hasattr(self, "_mangalate_langid"):
            from py3langid.langid import LanguageIdentifier, MODEL_FILE
            from manga_translator.translators.nllb import ISO_639_1_TO_FLORES_200
            detector = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
            detector.set_languages(list(ISO_639_1_TO_FLORES_200))
            self._mangalate_langid = detector
        detected = self._mangalate_langid.classify("\n".join(queries))[0]
        from_lang = self._map_detected_lang_to_translator(detected)
        if from_lang is None:
            raise ValueError("NLLB could not resolve source language")
    return self._translate_batch(from_lang, to_lang, queries)


_POOL = None


def provider_pool():
    """Rotation pool when setup.py stored several providers; None for one key."""
    global _POOL
    if _POOL is None:
        import os
        from pathlib import Path
        from providers import ProviderPool, parse_secret
        try:
            text = Path(os.environ.get("MANGALATE_API_KEY_FILE", "/run/secrets/provider_key")).read_text()
        except OSError:
            text = ""
        providers = parse_secret(text)
        _POOL = ProviderPool(providers) if providers else False
        if providers:
            print("BYOK: alternância entre " + ", ".join(p["name"] for p in providers), flush=True)
    return _POOL or None


def provider_client(pool, provider):
    import openai
    clients = pool.__dict__.setdefault("clients", {})
    if provider["name"] not in clients:
        clients[provider["name"]] = openai.AsyncOpenAI(api_key=provider["key"], base_url=provider["base"],
                                                       max_retries=0)
    return clients[provider["name"]]


def parse_numbered_lines(content, count):
    """Fallback for models that number lines as '1.', '1)', '[1]' or '<1>' instead of '<|1|>'.

    Accepted only when the numbers are exactly 1..count, in order, one per line,
    so a merged, missing or reordered bubble is still rejected.
    """
    import re
    pattern = re.compile(r"^\s*(?:<\|?(\d+)\|?>|\[(\d+)\]|(\d+)[.):])\s*(.*)$")
    numbers, texts = [], []
    for line in content.strip().splitlines():
        match = pattern.match(line)
        if match:
            numbers.append(int(next(g for g in match.groups()[:3] if g)))
            texts.append(match.group(4).strip())
        elif line.strip() and texts:
            texts[-1] = (texts[-1] + " " + line.strip()).strip()
        elif line.strip():
            return None
    if numbers != list(range(1, count + 1)) or any(not text for text in texts):
        return None
    return texts


def parse_plain_lines(content, count):
    """Fallback for answers with one translation per line and no markers at all.

    Accepted only when there are exactly `count` non-empty lines (Grand Blue 87:
    Groq answered 8 correct lines for 8 bubbles, without markers).
    """
    import re
    lines = [line.strip() for line in content.strip().splitlines() if line.strip()]
    # Numbered answers are judged only by parse_numbered_lines: a reordered "1. 3. 2."
    # must never be accepted here as plain lines.
    if any(re.match(r"^(?:<\|?\d+\|?>|\[\d+\]|\d+[.):])", line) for line in lines):
        return None
    return lines if count > 1 and len(lines) == count else None


# A marker the model mangled but whose number is clear: "<|5;|&gt;" (op1153-8a p14, Gemini).
MARKER = r"<\|(\d+)[;:,.]?\|(?:>|&gt;)"


def parse_marked(content, count):
    import re
    markers = list(re.finditer(MARKER, content))
    # One empty marker right after the last bubble ("<|10|>" before the terms line) is not a bubble.
    if markers and int(markers[-1].group(1)) == count + 1 and not content[markers[-1].end():].strip():
        content = content[:markers.pop().start()]
    if not markers and count == 1 and content:
        return [content]
    if not markers:
        fallback = parse_numbered_lines(content, count)
        if fallback is None:
            fallback = parse_plain_lines(content, count)
        if fallback is not None:
            return fallback
    if [int(marker.group(1)) for marker in markers] != list(range(1, count + 1)):
        raise ValueError("BYOK returned missing, duplicate or reordered markers")
    if content[:markers[0].start()].strip():
        raise ValueError("BYOK returned extra content before translations")
    translations = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(content)
        text = content[marker.end():end].strip()
        if not text:
            raise ValueError("BYOK returned an empty bubble")
        translations.append(text)
    return translations


# Work memory for the page being translated (memory.WorkMemory.context), set by the
# caller before each page like the page rows; terms the AI listed are collected here.
# Context variables: two pages can be in flight at once (core.py), each with its own.
import contextvars

_PAGE_CONTEXT = contextvars.ContextVar("mangalate_page_context", default=None)
_LEARNED_TERMS = contextvars.ContextVar("mangalate_learned_terms", default=None)
_PAGE_ROWS = contextvars.ContextVar("mangalate_page_rows", default=None)
# The reader's choice for speech written over the drawing: "preservar" leaves it as drawn,
# "traduzir" translates it too, cleaning only its letters (set per page like the rows).
_ART_MODE = contextvars.ContextVar("mangalate_art_mode", default="preservar")
ART_MODES = ("preservar", "traduzir")


def set_art_mode(mode):
    _ART_MODE.set(mode if mode in ART_MODES else "preservar")


def art_mode():
    return _ART_MODE.get()


def page_context():
    return _PAGE_CONTEXT.get()


DRAWN_KINDS = ("efeito_sonoro", "creditos", "logo")


def _left_as_speech(region):
    """Speech left as drawn: not a sound, credit, logo or scanned mark, with a letter or digit,
    and not an answer equal to the source (a name, an "OH..")."""
    import re
    background = getattr(region, "mangalate_background", None) or {}
    return (background.get("kind") not in (None, *DRAWN_KINDS) and not background.get("devolvida_igual")
            and bool(re.search(r"[^\W_]", str(getattr(region, "text", "")))))


def in_bubble(image, region_box, box):
    """True when the middle of ``box`` is in the bubble (or strip) of the text in ``region_box``;
    False when no bubble is found around it."""
    import cv2
    import numpy as np
    import lettering
    found = lettering.bubble_mask(image, tuple(int(v) for v in region_box))
    if found is None:
        return False
    mask, wx0, wy0 = found
    # The letters are holes in the flat interior; fill them so a point on a glyph counts.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = cv2.drawContours(np.zeros(mask.shape, np.uint8), contours, -1, 1, -1) > 0
    cx, cy = (box[0] + box[2]) // 2 - wx0, (box[1] + box[3]) // 2 - wy0
    return 0 <= cy < mask.shape[0] and 0 <= cx < mask.shape[1] and bool(mask[cy, cx])


def over_the_art(region):
    """Translated over what may be the drawing: speech over the art, or a system message on a
    whole panel of one tint (quality.system_card), where the tint may be a drawing."""
    background = getattr(region, "mangalate_background", None) or {}
    return bool(background.get("sobre_arte") or background.get("cartao"))


def review_counts(ctx):
    """What on the translated page is worth a look, for the app: speech left as drawn and
    speech translated over the art. Sounds, credits, logos and drawn marks stay on purpose."""
    preserved = sum(_left_as_speech(r) for r in getattr(ctx, "mangalate_preserved", None) or [])
    over_art = sum(over_the_art(r) for r in getattr(ctx, "text_regions", None) or [])
    return {"preserved": preserved, "over_art": over_art}


def _learned():
    terms = _LEARNED_TERMS.get()
    if terms is None:
        terms = []
        _LEARNED_TERMS.set(terms)
    return terms


def set_page_context(context):
    _PAGE_CONTEXT.set(context)
    _LEARNED_TERMS.set([])


def take_learned_terms():
    terms = list(_learned())
    _LEARNED_TERMS.set([])
    return terms


def strip_terms(content):
    """(answer without the optional <|termos|> line, terms); kept only if the answer parses."""
    if page_context() is None:
        return content, []
    from memory import split_terms
    return split_terms(content)


async def request_byok_translation(self, to_lang, prompt, client=None, model=None):
    system = self.chat_system_template.format(to_lang=to_lang)
    if page_context() is not None:
        from memory import context_block
        system += context_block(page_context(), prompt)
    messages = [{"role": "system", "content": system}]
    sample = self.get_chat_sample(to_lang)
    if sample:
        messages.extend([{"role": "user", "content": sample[0]},
                         {"role": "assistant", "content": sample[1]}])
    messages.append({"role": "user", "content": prompt})
    model = model or self.model
    if not model:
        from manga_translator.translators.keys import CUSTOM_OPENAI_MODEL
        model = CUSTOM_OPENAI_MODEL
    client = client or self.client
    from providers import short_reasoning
    extra = {"extra_body": {"reasoning_effort": "low"}} if short_reasoning(getattr(client, "base_url", ""), model) else {}
    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=self._MAX_TOKENS,
        temperature=self.temperature,
        top_p=self.top_p,
        **extra,
    )
    if isinstance(response, (str, bytes)):
        from providers import NotAnAnswer
        raise NotAnAnswer("BYOK address did not answer as a chat API")
    if not getattr(response, "choices", None):
        raise ValueError("BYOK returned no choices")
    choice = response.choices[0]
    content = getattr(getattr(choice, "message", None), "content", None)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("BYOK returned empty content")
    if getattr(choice, "finish_reason", None) == "length":
        raise ValueError("BYOK answer cut by max_tokens")
    usage = response.usage
    self.token_count_last = (getattr(usage, "total_tokens", 0) or 0) if usage else 0
    self.token_count += self.token_count_last
    return content


async def translate_byok(self, from_lang, to_lang, queries):
    import asyncio
    translations = []
    # Avoid the upstream loop which restarts still-running paid requests.
    self.client.max_retries = 0
    from providers import timeout_for
    pool = provider_pool()
    offset = 0
    for prompt, count in self._assemble_prompts(from_lang, to_lang, queries):
        sources = list(queries[offset:offset + count])
        offset += count
        if pool:
            async def ask(provider, prompt):
                content = await asyncio.wait_for(
                    self._request_translation(to_lang, prompt, provider_client(pool, provider), provider["model"]),
                    timeout=timeout_for(provider))
                answer, terms = strip_terms(content)
                extracted = (self.extract_capture_groups(answer, rf"{self.rgx_capture}") or "").strip()
                return content, extracted, terms

            async def attempt(provider, prompt=prompt, count=count, sources=sources):
                content, extracted, terms = await ask(provider, prompt)
                try:
                    parsed = parse_marked(extracted, count)
                except ValueError as exc:
                    # Kept in memory for the local --diagnostics report only; never logged.
                    pool.__dict__.setdefault("raw", []).append((provider["name"], count, prompt, content))
                    # One second try with the marker problem pointed out before the page goes to
                    # the next AI (op1153-6a: Gemini merged two bubbles on three pages and the
                    # weaker reserve wrote Spanish).  A limit or timeout here rests the provider.
                    print("Second try: answer out of format", flush=True)
                    content, extracted, terms = await ask(provider, prompt + "\n\n" + marker_note(extracted, count))
                    try:
                        parsed = parse_marked(extracted, count)
                    except ValueError:
                        pool.__dict__["raw"].append((provider["name"], count, prompt, content))
                        raise exc
                notes = answer_problems(sources, parsed)
                if notes:
                    # One second try with the problems pointed out; the better answer stays.
                    from quality import UNCHANGED_NOTE
                    same = sum(UNCHANGED_NOTE in note for note in notes)
                    print(f"Second try: {len(notes)} problem(s) in the answer"
                          + (f", {same} returned unchanged" if same else ""), flush=True)
                    try:
                        _, again, again_terms = await ask(provider, prompt + "\n\nA previous answer had these problems; "
                                                          "avoid them and keep every marker:\n" + "\n".join(notes))
                        retried = parse_marked(again, count)
                        if len(answer_problems(sources, retried)) < len(notes):
                            parsed, terms = retried, again_terms
                    except Exception as exc:
                        if type(exc).__name__ == "AllProvidersResting":
                            raise
                _learned().extend(terms)
                return parsed
            translations += await pool.run(attempt)
            continue
        content = await asyncio.wait_for(self._request_translation(to_lang, prompt), timeout=180)
        answer, terms = strip_terms(content)
        translations += parse_marked(self.extract_capture_groups(answer, rf"{self.rgx_capture}").strip(), count)
        _learned().extend(terms)
    return translations


def marker_note(answer, count):
    """What was wrong with the markers of an answer, for the second try (no answer text)."""
    import re
    found = [int(n) for n in re.findall(MARKER, answer or "")]
    missing = [n for n in range(1, count + 1) if n not in found]
    twice = sorted({n for n in found if found.count(n) > 1})
    extra = sorted({n for n in found if n > count})
    problems = ([f"missing {', '.join(f'<|{n}|>' for n in missing)}"] if missing else []) + \
               ([f"repeated {', '.join(f'<|{n}|>' for n in twice)}"] if twice else []) + \
               ([f"no region {', '.join(f'<|{n}|>' for n in extra)}"] if extra else [])
    if not problems:
        problems = ["text before <|1|> or an empty region"] if found == list(range(1, count + 1)) \
            else ["markers out of order"]
    return ("A previous answer broke the format (" + "; ".join(problems) +
            f"). Answer again with exactly {count} lines, <|1|> to <|{count}|> in order, one translation per "
            "marker: never merge two regions into one, even when they form one sentence.")


def answer_problems(sources, translations):
    """Dropped names and unfounded feminine forms (quality.translation_problems) for this page."""
    from quality import translation_problems
    context = page_context() or {}
    earlier = " ".join(pair.get("original", "") for page in context.get("previous") or []
                       for pair in (page if isinstance(page, list) else []) if isinstance(pair, dict))
    return translation_problems(sources, translations, context.get("glossary") or [], earlier)


def validate_byok_results(original_translate):
    async def translate(self, from_lang, to_lang, queries):
        result = await original_translate(self, from_lang, to_lang, queries)
        if len(result) != len(queries) or any(not isinstance(text, str) or not text.strip() for text in result):
            raise ValueError("BYOK returned incomplete translations")
        return result
    return translate


def legacy_quality():
    """MANGALATE_LEGACY_QUALITY=true restores 0.5.2 cleanup/spacing for A/B comparison."""
    import os
    return os.environ.get("MANGALATE_LEGACY_QUALITY", "false").lower() == "true"


def protect_art(config):
    # Profiles keep ignore_bubble=8 as the "protect text on artwork" switch;
    # the gateway sets it to 0 when MANGALATE_ALLOW_ART_TEXT=true.
    value = getattr(config.ocr, "ignore_bubble", 0) or 0
    return 1 <= value <= 50


# Rows of the page inside the strip being translated (seams.Strip), set by the
# caller before each page (a context variable, see the page context above).
def set_page_rows(top, bottom):
    _PAGE_ROWS.set((int(top), int(bottom)))


def on_page(regions, rows):
    """Regions whose text touches the page rows; the rest lie wholly in borrowed context.

    TBATE (new episode) p6: the top of a bubble belonging to p7, cut by the end
    of the borrowed strip, was sent to the AI as "AWW, THATS N" and came back
    untranslated.  Such regions are never part of the page and only confuse the
    translation, so they are dropped before it.
    """
    if not rows:
        return list(regions), []
    top, bottom = rows
    inside, outside = [], []
    for region in regions:
        y0, y1 = float(region.xyxy[1]), float(region.xyxy[3])
        (inside if y1 > top and y0 < bottom else outside).append(region)
    return inside, outside


def is_sound_effect(text):
    """Japanese lettering in an English scan is a sound effect drawn on the art.

    Grand Blue 87 p6: the line repair joined "BOB" to the kana "ぷか" below it;
    the OCR read "BOBふ。か", the AI answered "Bob?" and the effect was erased.
    Kana or kanji with only a few Latin letters around them is left as drawn.
    """
    import re
    from quality import english_sound_effect, stray_cjk
    text = stray_cjk(str(text or ""))
    if not re.search(r"[\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f]", text):
        return english_sound_effect(text)
    return len(re.findall(r"[A-Za-z]", text)) < 12


CREDIT = None


def is_credit(text):
    """Title, credit and scan-group lettering stays as drawn.

    TBATE new p84 "THE BEGINNING AFTER™END"; TBATE 236 p27 the "thunderscans"
    watermark was translated; TBATE 240 p68 "Original Art by: YOYO" became "Arte original por: YOY".
    A chapter subtitle read with its staff ("By ... Translation: ... Lettering: ...", One Piece
    1153 p1) would otherwise be cleaned and written over as one paragraph.  A chapter heading
    ("Chapter 1161: ...", One Piece 1161 p3) came out at about half the size of its capitals.
    """
    import re
    global CREDIT
    if CREDIT is None:
        # A trademark sign standing alone is a short word misread (Manga teste 2 p2: "IN" over
        # "SHORT," read "™", and the speech was kept in English as a credit).
        CREDIT = re.compile(r"(?<=\w)[™®]|[™®](?=\w)|©\s*\w|\b\w{3,}scans?\b|discord|patreon|ko-?fi|www\.|\.(?:com|net|org|gg)\b"
                            r"|by\s*:|\b(?:tl|pr|ts|qc|raws?|editor|proofreader|typesetter|translator|cleaner|redrawer)\s*:"
                            r"|\b(?:translation|lettering|letterer|illustrations?)\s*:"
                            r"|\btapa\w*\W{0,3}origin"
                            r"|^\W*(?:chapter|episode|ch\.|ep\.)\s*\d+\b"
                            r"|read (?:the |this |more |latest )?chapters? (?:at|on)|support us|our (?:web)?site",
                            re.I)
    return bool(CREDIT.search(str(text or "")))


HEADING = None


def chapter_heading(text):
    """True for a chapter heading ("CHAPTER 2 ...") with no staff credit in it."""
    import re
    global HEADING
    if HEADING is None:
        HEADING = re.compile(r"^\W*(?:chapter|episode|ch\.|ep\.)\s*\d+\b", re.I)
    text = str(text or "")
    if not HEADING.search(text):
        return False
    return not is_credit(HEADING.sub("", text, count=1))


CREDIT_ROLE = None


def credits_page(regions):
    """Two or more staff credits ("Story and adaptation by:", "Original Art by:") make a credits page."""
    import re
    global CREDIT_ROLE
    if CREDIT_ROLE is None:
        CREDIT_ROLE = re.compile(r"by\s*:|adaptation|original art|story and|produced\s*by", re.I)
    return sum(bool(CREDIT_ROLE.search(str(getattr(r, "text", "") or ""))) for r in regions) >= 2


def credit_followers(regions):
    """Ids of the lines right below a credit: "Original Art by:" / "EternalUwU, chacha" (TBATE 240 p68)."""
    from quality import same_block
    credits = [r for r in regions if is_credit(getattr(r, "text", ""))]
    follow = set()
    for region in regions:
        if any(c is region for c in credits):
            continue
        try:
            if any(same_block(c, region) for c in credits):
                follow.add(id(region))
        except (AttributeError, TypeError, ValueError):
            pass
    return follow


# A bubble's interior is at least this many times the text box's area; the search clips
# open sides to the box, so a fill no larger than the box is open page around the text, not a bubble.
BUBBLE_BEYOND_BOX = 1.1


def join_split_blocks(regions, image, text_mask=None):
    """One speech the detector split in two stacked regions becomes one region again.

    Otherwise each piece is translated alone ("o de verdade" / "Treino") and
    both translations are fitted to the same bubble, one over the other.
    """
    import cv2
    import numpy as np
    import lettering
    from quality import join_blocks, absorb_contained, column_groups, block_groups, paragraph_of, text_blocks, _box

    page_blocks = None
    if text_mask is not None:
        try:
            page_blocks = text_blocks(np.asarray(text_mask),
                                      [_box(q) for r in regions for q in np.asarray(getattr(r, "lines", []))])
        except Exception:  # never lose a page over this
            page_blocks = None

    def inside(a, b):
        # Two paragraphs side by side, separated below, are two speeches even in one open bubble.
        if getattr(a, "mangalate_block", None) is not None and getattr(b, "mangalate_block", None) is not None                 and a.mangalate_block[0] == b.mangalate_block[0] and a.mangalate_block[1] != b.mangalate_block[1]:
            return False
        ax0, ay0, ax1, ay1 = (int(v) for v in a.xyxy)
        found = lettering.bubble_mask(image, (ax0, ay0, ax1, ay1))
        if found is not None:
            mask, wx0, wy0 = found
            # The letters are holes in the flat interior; fill them so a point on a glyph counts.
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mask = cv2.drawContours(np.zeros(mask.shape, np.uint8), contours, -1, 1, -1) > 0
            if mask.sum() < BUBBLE_BEYOND_BOX * (ax1 - ax0) * (ay1 - ay0):
                found = None
        if found is None:
            # Text written on the page, no bubble: the pieces of one paragraph are one speech.
            if page_blocks is None:
                return False
            pa = paragraph_of(page_blocks, [_box(q) for q in np.asarray(a.lines)])
            return pa is not None and pa == paragraph_of(page_blocks, [_box(q) for q in np.asarray(b.lines)])
        bx0, by0, bx1, by1 = (int(v) for v in b.xyxy)
        cx, cy = (bx0 + bx1) // 2 - wx0, (by0 + by1) // 2 - wy0
        return 0 <= cy < mask.shape[0] and 0 <= cx < mask.shape[1] and bool(mask[cy, cx])

    def make(a, b):
        return type(a)(np.concatenate([np.asarray(a.lines), np.asarray(b.lines)]), list(a.texts) + list(b.texts),
                       font_size=max(a.font_size, b.font_size), angle=a.angle, prob=min(a.prob, b.prob),
                       fg_color=a.fg_colors, bg_color=a.bg_colors)

    def absorb(outer, inner):
        # Lines in reading order: "LOOKS / LIKE / IORI..." (Grand Blue p25), not "LOOKS IORI ... LIKE".
        pairs = list(zip(np.asarray(outer.lines), outer.texts)) + list(zip(np.asarray(inner.lines), inner.texts))
        pairs.sort(key=lambda p: float(np.asarray(p[0], float)[:, 1].mean()))
        return type(outer)(np.stack([p[0] for p in pairs]), [p[1] for p in pairs],
                           font_size=max(outer.font_size, inner.font_size), angle=outer.angle,
                           prob=min(outer.prob, inner.prob), fg_color=outer.fg_colors, bg_color=outer.bg_colors)

    if image is None or not all(hasattr(r, "xyxy") and hasattr(r, "lines") for r in regions):
        return regions
    horizontal = [r for r in regions if getattr(r, "horizontal", True)]
    others = [r for r in regions if not getattr(r, "horizontal", True)]
    def columns(region):
        # Two speeches side by side that the merge read as one, line by line interleaved.
        boxes = [_box(q) for q in np.asarray(region.lines)]
        from quality import stutter_split
        lobes = stutter_split(boxes, list(region.texts))
        if lobes:  # a stutter in a lobe of its own: two speeches, never joined back (inside)
            lines, texts = np.asarray(region.lines), list(region.texts)
            parts = [type(region)(lines[g], [texts[i] for i in g], font_size=region.font_size, angle=region.angle,
                                  prob=region.prob, fg_color=region.fg_colors, bg_color=region.bg_colors) for g in lobes]
            for k, part in enumerate(parts):
                part.mangalate_block = (id(region), k)
                # The stutter's lobe is small and its rim may touch the drawing: it is told bubble or
                # art by the speech it was split from (classify_regions).
                part.mangalate_lobe_lines = lines[lobes[-1]]
            return parts
        groups = column_groups(boxes)
        gaps = [min(boxes[i][0] for i in b) - max(boxes[i][2] for i in a) for a, b in zip(groups, groups[1:])]
        paragraphs = False
        if (len(groups) < 2 or min(gaps) <= 0) and text_mask is not None and len(region.texts) == len(boxes):
            groups, paragraphs = block_groups(np.asarray(text_mask), boxes), True
            groups = sorted(groups, key=lambda g: min(boxes[i][0] for i in g))
            gaps = [1] * (len(groups) - 1) or [0]
        if len(groups) < 2 or min(gaps) <= 0 or max(len(g) for g in groups) < 2 or len(region.texts) != len(boxes):
            return [region]
        lines, texts = np.asarray(region.lines), list(region.texts)
        parts = [type(region)(lines[g], [texts[i] for i in g], font_size=region.font_size, angle=region.angle,
                              prob=region.prob, fg_color=region.fg_colors, bg_color=region.bg_colors)
                 for g in (sorted(g, key=lambda i: boxes[i][1]) for g in groups)]
        if paragraphs:
            for k, part in enumerate(parts):
                part.mangalate_block = (id(region), k)
        return parts

    try:
        split = [part for region in horizontal for part in columns(region)]
        if len(split) > len(horizontal):
            print(f"Region split: {len(split) - len(horizontal)} column(s) separated", flush=True)
        horizontal = split
        before = len(horizontal)
        horizontal = absorb_contained(horizontal, absorb, inside)
        if len(horizontal) < before:
            print(f"Region join: {before - len(horizontal)} line(s) inside another speech joined", flush=True)
        joined = join_blocks(horizontal, make, inside)
    except Exception as exc:  # never lose a page over this
        print(f"Region join skipped: {type(exc).__name__}", flush=True)
        return regions
    if len(joined) < len(horizontal):
        print(f"Region join: {len(horizontal) - len(joined)} split speech(es) joined", flush=True)
    return joined + others


PUNCTUATION_GLYPHS = str.maketrans({"⁈": "?!", "⁉": "!?", "‼": "!!", "⁇": "??"})


def fix_ocr(regions):
    """OCR letter mix-ups ("TM LINEAMILIAR" -> "I'M UNFAMILIAR") fixed before translation."""
    from quality import fix_ocr_words
    keep = [g.get("source", "") for g in (page_context() or {}).get("glossary") or [] if isinstance(g, dict)]
    total = 0
    for region in regions:
        # One-glyph marks the lettering font lacks ("⁈") came back from the AI and were drawn as
        # boxes (One Piece 1161 p7, p9): they are written as plain punctuation before translation.
        if isinstance(getattr(region, "text", None), str):
            from quality import stray_cjk
            region.text = stray_cjk(region.text.translate(PUNCTUATION_GLYPHS))
        try:
            text, changed = fix_ocr_words(getattr(region, "text", ""), keep)
        except Exception as exc:  # never lose a page over this
            print(f"OCR fix skipped: {type(exc).__name__}", flush=True)
            return
        if changed:
            region.text = text
            total += changed
    if total:
        print(f"OCR fix: {total} word(s)", flush=True)


def scanned_sounds(regions, bubbles, rows=None):
    """Split off text found only by the bubble scan that does not read as a line of speech.

    The scan also catches a sound drawn in a closed shape ("GRAB", "REEE"); those
    stay as drawn.  Two or more rows of letters with a common word are speech even
    when the OCR kept one word (Grand Blue p23: "ASS- / HOLE..." read as "ASS").
    Returns (kept regions, regions left as art).
    """
    from quality import reads_as_speech, spaced_words
    if not bubbles:
        return regions, []
    rows = list(rows or [1] * len(bubbles))
    kept, drawn = [], []
    for region in regions:
        x0, y0, x1, y1 = (int(v) for v in region.xyxy)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        found = [k for k, b in enumerate(bubbles) if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
        text = getattr(region, "text", "")
        if found and not reads_as_speech(text, several_rows=rows[found[0]] >= 2, joined=True):
            region.mangalate_background = {"kind": "efeito_sonoro"}
            drawn.append(region)
        else:
            if found and isinstance(text, str):
                region.text = spaced_words(text)  # the AI reads "THIS IS", not "THISIS"
            kept.append(region)
    if drawn:
        print(f"Bubble scan: {len(drawn)} kept as art: {[getattr(r, 'text', '') for r in drawn]}", flush=True)
    return kept, drawn


def drop_duplicates(regions):
    """A second, worse reading of the same letters is dropped (quality.duplicate_regions)."""
    from quality import duplicate_regions
    try:
        boxes = [tuple(int(v) for v in r.xyxy) for r in regions]
        drop = duplicate_regions(boxes, [getattr(r, "text", "") for r in regions])
    except Exception as exc:  # never lose a page over this
        print(f"Duplicate check skipped: {type(exc).__name__}", flush=True)
        return regions
    if drop:
        print(f"Duplicate regions: {len(drop)} dropped at {[boxes[i] for i in sorted(drop)]}", flush=True)
    return [r for i, r in enumerate(regions) if i not in drop]


def set_aside_punctuation(ctx):
    """Take lines of only punctuation ("...!!") out before the engine merges the lines.

    The engine joins lines of about the same height and drops text with no letters, so the
    dots and "!!" under a word stayed in English (One Piece 1161 p5, "URGH / ...!!").  They
    are given back to the speech they end once the blocks are classified (end_punctuation).
    """
    import re
    lines = list(getattr(ctx, "textlines", None) or [])
    alone = [l for l in lines if getattr(l, "direction", "h") == "h" and str(getattr(l, "text", "") or "").strip()
             and not any(ch.isalnum() for ch in str(l.text)) and re.search(r"[.!?…‼⁇⁈⁉]", str(l.text))]
    ctx.mangalate_punctuation = alone
    if alone:
        ctx.textlines = [l for l in lines if all(l is not a for a in alone)]


def owned_punctuation(regions, alone):
    """(region, punctuation line) pairs: each line set aside goes to the speech it ends."""
    from quality import punctuation_owners, _box
    # Each line of a block on its own: the distance is measured to its nearest line, in that
    # line's height, not to the whole block (One Piece 1161 p16: a "!!!" of a sound effect
    # below a long speech is not its end).
    lines, owner, texts = [], [], []
    for k, region in enumerate(regions):
        text = getattr(region, "text", "") or "x"
        for quad in getattr(region, "lines", []):
            lines.append(_box(quad))
            owner.append(k)
            texts.append(text)
    count = len(lines)
    found = punctuation_owners(lines + [_box(l.pts) for l in alone], texts + [str(l.text) for l in alone])
    return [(regions[owner[j]], alone[i - count]) for i, j in found.items() if i >= count and j < count]


def end_punctuation(ctx, kept):
    """Each line set aside by set_aside_punctuation joins the translated block it ends.

    Only blocks kept for translation take one, and the line is added to their lines (so it is
    cleaned and the box still follows each line), after the art decision was taken on the
    speech alone.  A line no kept speech owns is dropped, as the engine did.
    """
    alone = getattr(ctx, "mangalate_punctuation", None) or []
    if not alone or not kept:
        return
    try:
        from functools import cached_property
        import numpy as np
        from quality import _box
        joined = 0
        kept_ids = {id(r) for r in kept}
        everyone = list(kept) + [r for r in (getattr(ctx, "mangalate_preserved", None) or []) if id(r) not in kept_ids
                                 and getattr(r, "lines", None) is not None and len(r.lines)]
        for region, line in owned_punctuation(everyone, alone):
            if id(region) not in kept_ids:
                continue  # it ends a sound effect or speech left as drawn: it stays as drawn too
            quad = np.asarray(line.pts, np.int32).reshape(1, 4, 2)
            below = _box(line.pts)[1] >= region.xyxy[1]
            region.lines = np.concatenate([region.lines, quad] if below else [quad, region.lines])
            region.texts = list(getattr(region, "texts", []) or [])
            region.texts = region.texts + [str(line.text)] if below else [str(line.text)] + region.texts
            region.text = f"{region.text} {line.text}" if below else f"{line.text} {region.text}"
            for name, attr in type(region).__dict__.items():
                if isinstance(attr, cached_property):
                    region.__dict__.pop(name, None)
            joined += 1
        if joined:
            print(f"Punctuation joined: {joined} line(s)", flush=True)
    except Exception as exc:  # the punctuation is dropped, as before
        print(f"Punctuation join skipped: {type(exc).__name__}", flush=True)


def _block_lines(region):
    """Lines of a block whose ink speech_goes_on takes as another block's.

    A line of English the merge put into a block of drawn kana ("SCISSORS" over the kana
    of the same cry) stays as drawn with it: its ink is still the rest of the speech above
    (Manga teste p11: "Pedra, papel-" came out over a half-cleaned "SCISSORS").
    """
    texts = list(getattr(region, "texts", None) or [])
    if not is_sound_effect(getattr(region, "text", "")) or len(texts) != len(region.lines):
        return list(region.lines)
    return [line for line, text in zip(region.lines, texts) if is_sound_effect(str(text))]


def drop_window_buttons(region):
    """The buttons in the corner of a system window, read by the OCR as a line ("曰回"), leave the region.

    Manhwa teste p51: they were translated with the speech and would be cleaned.  A line with no
    Latin letter, digit or end of sentence goes when another line of the window has them; a line of
    "!!" or "..." is speech.
    """
    import functools
    import re
    import numpy as np
    texts = list(getattr(region, "texts", None) or [])
    lines = np.asarray(getattr(region, "lines", []))
    if len(texts) != len(lines) or len(texts) < 2:
        return
    keep = [i for i, text in enumerate(texts) if re.search(r"[A-Za-z0-9À-ÿ.!?…]", str(text))]
    if not keep or len(keep) == len(texts):
        return
    region.lines = lines[keep]
    region.texts = [texts[i] for i in keep]
    region.text = " ".join(str(t) for t in region.texts)
    for name, attr in vars(type(region)).items():  # the engine's box of the lines is computed once
        if isinstance(attr, functools.cached_property):
            region.__dict__.pop(name, None)


def mark_turned(regions, turns, arcs=None, shouts=None):
    """Give each block whose lines were all read turned the same way (read_sideways) that way.

    The engine orders vertical lines right to left, as Japanese columns are read; lines running up
    the page ('cw') are read left to right, so their texts are put back in that order.
    """
    import numpy as np
    for region in regions:
        ways = {turns.get(_box_key(line)) for line in region.lines}
        region.mangalate_turn = None
        if len(ways) != 1 or None in ways:
            continue
        way = ways.pop()
        region.mangalate_turn = way
        region.mangalate_shout = way == "stack" and any(_box_key(line) in (shouts or ()) for line in region.lines)
        if way == "arc":  # its letters' path, for the lettering
            region.mangalate_arc = (arcs or {}).get(_box_key(region.lines[0]))
        if way == "cw" and len(region.texts) > 1:
            order = sorted(range(len(region.lines)), key=lambda k: float(np.asarray(region.lines[k])[:, 0].mean()))
            region.lines = np.asarray([region.lines[k] for k in order])
            region.texts = [region.texts[k] for k in order]
            region.text = " ".join(str(t) for t in region.texts if t)


def classify_regions(original_merge):
    """Decide once, before translation, which blocks are cleaned and translated.

    A block on artwork is removed from the page's regions, so it is neither
    translated, masked nor rendered: the original stays intact and the block is
    reported for review instead of receiving Portuguese over English.
    """
    async def merge(self, config, ctx):
        import cv2
        import numpy as np
        from quality import classify_region
        set_aside_punctuation(ctx)
        regions = await original_merge(self, config, ctx)
        ctx.mangalate_preserved = []
        mark_turned(regions or [], getattr(ctx, "mangalate_turns", None) or {}, getattr(ctx, "mangalate_arcs", None),
                    getattr(ctx, "mangalate_shouts", None))
        if regions:
            regions, context_only = on_page(regions, _PAGE_ROWS.get())
            if context_only:
                print(f"Region check: {len(context_only)} only in the neighbouring pages, skipped", flush=True)
            regions = join_split_blocks(regions, ctx.img_rgb, getattr(ctx, "mask_raw", None))
            regions = drop_duplicates(regions)
            regions, drawn = scanned_sounds(regions, getattr(ctx, "mangalate_scanned", []),
                                            getattr(ctx, "mangalate_scanned_rows", None))
            ctx.mangalate_preserved.extend(drawn)
        if not regions or not protect_art(config):
            end_punctuation(ctx, regions or [])
            fix_ocr(regions or [])
            return regions
        image, raw = ctx.img_rgb, ctx.mask_raw
        if raw is not None and raw.shape[:2] != image.shape[:2]:
            raw = cv2.resize(raw, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        follow = credit_followers(regions)
        if credits_page(regions):
            # End-of-chapter credits: the logo, the platform seal and every name stay as drawn
            # (TBATE 240 p68: the logo read as "FTERTHEEND" became "After the end").
            follow |= {id(r) for r in regions}
        kept = []
        try:  # "HUH" over "?" reads as speech only with its "?" (One Piece 1161 p7)
            endings = owned_punctuation(regions, getattr(ctx, "mangalate_punctuation", None) or [])
        except Exception:
            endings = []
        for region in regions:
            text = getattr(region, "text", "")
            # A chapter heading in a bubble of its own ("CHAPTER 2 / HOT, RUGGED AND BIG", Manga
            # teste 2 p3) is read like the speech around it: translated in the bubble.  Over the
            # art, or with staff credits, it stays as drawn, unless its letters run along an arc
            # (read by read_arcs): a heading lettered for show, which the art gate below decides.
            if (chapter_heading(text) and id(region) not in follow and not is_sound_effect(text)
                    and (getattr(region, "mangalate_turn", None) == "arc"
                         or classify_region(image, raw, region.lines).get("kind") == "interior")):
                pass
            elif is_sound_effect(text) or is_credit(text) or id(region) in follow:
                if id(region) in follow and not is_sound_effect(text):
                    region.mangalate_background = {"kind": "creditos"}
                    ctx.mangalate_preserved.append(region)
                    continue
                region.mangalate_background = {"kind": "efeito_sonoro" if is_sound_effect(text) else "creditos"}
                ctx.mangalate_preserved.append(region)
                continue
            region.mangalate_background = classify_region(image, raw, getattr(region, "mangalate_lobe_lines", region.lines))
            # A system window of a game webtoon (quality.system_window): translated, cleaned inside
            # its frame and lettered there in the colour and size of its letters.
            if region.mangalate_background["kind"] in ("interior", "art", "tracos"):
                card = False
                try:
                    from quality import system_card, system_window, tilted_window
                    window = system_window(image, region.lines)
                    if window is None and region.mangalate_background["kind"] != "interior":
                        # A system message on a whole panel of one tint: lettered as a window, in
                        # the room of its panel (a bubble that reads as interior keeps its path).
                        window = system_card(image, region.lines)
                        card = window is not None
                    if window is None and region.mangalate_background["kind"] != "interior":
                        window = tilted_window(image, region.lines)  # a window drawn tilted in the panel
                except Exception as exc:  # the region goes on as before
                    print(f"System window skipped: {type(exc).__name__}", flush=True)
                    window = None
                if window is not None:
                    region.mangalate_background["kind"] = "janela"
                    if card:
                        region.mangalate_background["cartao"] = True
                    region.mangalate_window = window
                    drop_window_buttons(region)
                    kept.append(region)
                    continue
            if region.mangalate_background["kind"] == "art":
                # Light letters glowing in a black bubble: the glow is no drawing (quality.glowing_letters).
                try:
                    from quality import glowing_letters
                    if glowing_letters(image, raw, region.lines):
                        region.mangalate_background["kind"] = "interior"
                        region.mangalate_background["brilho"] = True
                except Exception as exc:  # the region goes on as art
                    print(f"Glowing letters skipped: {type(exc).__name__}", flush=True)
            if region.mangalate_background["kind"] == "interior":
                # Light letters on a dark ground: their size and colour, for the lettering (the
                # letters go with the cleaning).
                try:
                    from quality import light_on_dark
                    region.mangalate_light = light_on_dark(image, region.lines)
                except Exception as exc:  # lettered as before
                    print(f"Light letters skipped: {type(exc).__name__}", flush=True)
            # Outlined lettering over the art is translated; only the letters and their outline are cleaned.
            if region.mangalate_background["kind"] == "contorno":
                from quality import outlined_area, outlined_colours
                if not outlined_area(image, region.lines).any():
                    # Nothing to clean: the translation would be written over the English.
                    region.mangalate_background["kind"] = "art"
                    ctx.mangalate_preserved.append(region)
                    continue
                fg, bg = outlined_colours(image, region.lines)
                region.fg_colors, region.bg_colors = np.array(fg), np.array(bg)
            # A speech written over the drawing, on a mostly light page (One Piece 1161 p5
            # "WELL, CONSIDERING..."), is translated too: only its letters are cleaned.
            if region.mangalate_background["kind"] == "art":
                try:
                    from quality import HALO_COVER, halo_cover, lines_unread, reads_as_speech, speech_goes_on, speech_on_paper
                    ending = " ".join(str(line.text) for owner, line in endings if owner is region)
                    turn = getattr(region, "mangalate_turn", None)
                    # A line written turned over the drawing is checked as it reads (Manga teste 2
                    # p8: "ARE YOU ALRIGHT?" down the side of a bubble), and letters stacked one per
                    # row pass, since they are lettered stacked (p11: "A MAN'S" in a halo).
                    page, mask, quads = image, raw, region.lines
                    if turn in ("cw", "ccw"):
                        from quality import turn_page, turn_points
                        page, mask = turn_page(image, turn), turn_page(raw, turn)
                        quads = []
                        for quad in region.lines:
                            pts = turn_points(quad, turn, image.shape)
                            (a, b), (c, d) = pts.min(axis=0), pts.max(axis=0)
                            quads.append(np.array([[a, b], [c, b], [c, d], [a, d]], np.float32))
                    if reads_as_speech(f"{text} {ending}".strip(), len(region.lines) > 1):
                        # Light capitals with a thin outline in a halo, a caption drawn as a sticker over
                        # the art (p2): their colours, for lettering the translation the same way.
                        from quality import outlined_in_halo
                        on_paper = turn is None and speech_on_paper(image, raw, region.lines)
                        sticker = outlined_in_halo(image, raw, region.lines) if turn is None and not on_paper else None
                        if on_paper:
                            region.mangalate_background["kind"] = "tracos"
                            region.mangalate_background["fala"] = True
                        elif ((sticker or turn == "arc" or speech_on_paper(page, mask, quads, paper_share=0, masked_share=0,
                                                                         stacked_ok=turn == "stack"))
                              and halo_cover(page, mask, quads) >= HALO_COVER
                              and not speech_goes_on(raw, region.lines, [q for r in regions for q in _block_lines(r)])
                              and not lines_unread(region.lines, getattr(region, "texts", None))):
                            # Dark letters with a white halo over the drawing, in both modes (Manga
                            # teste p15, p22: five speeches stayed in English): the model draws the
                            # art back under its letters and halo, blurred where the drawing is
                            # detailed, and the translation gets a halo of its own.  Only when the
                            # cleaning takes all the ink on the lines (the halo shows the letters
                            # the detector missed) and no line of it was lost or misread; listed
                            # for review.
                            region.mangalate_background["kind"] = "tracos"
                            region.mangalate_background["fala"] = True
                            region.mangalate_background["sobre_arte"] = True
                            if sticker:
                                region.mangalate_background["letreiro"] = True
                                region.mangalate_sticker = sticker
                            try:  # the size and weight of its capitals, for the lettering (the letters go with the cleaning)
                                from quality import heavy_letters, letter_height
                                region.mangalate_letters = letter_height(image, region.lines)
                                region.mangalate_heavy = heavy_letters(image, region.lines)
                            except Exception as exc:
                                print(f"Letter height skipped: {type(exc).__name__}", flush=True)
                except Exception as exc:  # the speech stays as drawn, as before
                    print(f"Speech on paper skipped: {type(exc).__name__}", flush=True)
            # Lettering on a white part of the drawing, crossed by its strokes: translated, and
            # only the letters are cleaned (quality.letters_area).
            if region.mangalate_background["kind"] == "tracos":
                from quality import drawn_title, letters_area, reads_as_speech
                if drawn_title(image.shape, region.lines) and not reads_as_speech(text, len(region.lines) > 1):
                    # A logo or a title drawn as a graphic: its outlines read as strokes.  A big
                    # shout over speed lines reads as a line of English and is still translated.
                    region.mangalate_background["kind"] = "logo"
                    ctx.mangalate_preserved.append(region)
                    continue
                if not letters_area(image, raw, region.lines).any():
                    region.mangalate_background["kind"] = "art"
                    ctx.mangalate_preserved.append(region)
                    continue
            if region.mangalate_background["kind"] in ("interior", "contorno", "tracos"):
                try:
                    from quality import unread_in_block
                    unread = unread_in_block(region.lines, getattr(ctx, "mangalate_unread", None),
                                             lambda box, region=region: in_bubble(image, region.xyxy, box))
                except Exception as exc:  # translated as before
                    print(f"Unread check skipped: {type(exc).__name__}", flush=True)
                    unread = False
                if unread:
                    # Part of the paragraph could not be read (Manga teste 2 p14): translated
                    # alone, the rest said something else beside the English. Kept, for review.
                    region.mangalate_background["kind"] = "ilegivel"
                    ctx.mangalate_preserved.append(region)
                    continue
                kept.append(region)
            else:
                ctx.mangalate_preserved.append(region)
        print(f"Region check: kept={len(kept)} preserved_original={len(ctx.mangalate_preserved)}", flush=True)
        end_punctuation(ctx, kept)
        fix_ocr(kept)
        return kept
    return merge


def detection_fallback(original_detect):
    """When CTD finds no text on a page, try the default detector once.

    CTD groups lines of one bubble better, but missed the serif lettering of
    burst bubbles (episode 65, pages 101/102) that the default detector finds.
    """
    async def detect(self, config, ctx):
        result = await original_detect(self, config, ctx)
        detector = getattr(config.detector.detector, "value", config.detector.detector)
        if (result and result[0]) or detector != "ctd":
            return result
        retry = config.model_copy(deep=True)
        retry.detector.detector = type(config.detector.detector)("default")
        retry.detector.detection_size = 1536
        second = await original_detect(self, retry, ctx)
        if second and second[0]:
            print(f"Detection fallback: ctd=0 default={len(second[0])}", flush=True)
            return second
        return result
    return detect


async def second_opinion(detect, self, config, ctx, textlines, mask_raw):
    """The lines CTD missed, from the default detector: (textlines, mask_raw) with them added.

    Manga teste 2 (a 4-koma of small bubbles in bold italics): CTD left out the last line of
    "WHAT / THE / HELL?", the "NEXT" of "HEY, / NEXT / TERM!" and the whole bubble "HALF
    PRICE", which the default detector finds.
    A line whose letters CTD's mask left out (quality.missed_lines) is added with its own
    pixels of the second mask; CTD's lines stay as they were: where both found a line, CTD
    splits and groups it better.
    """
    import numpy as np
    from quality import missed_lines, _box
    detector = getattr(getattr(config, "detector", None), "detector", None)
    if getattr(detector, "value", detector) != "ctd" or not textlines:
        return textlines, mask_raw
    try:
        retry = config.model_copy(deep=True)
        retry.detector.detector = type(config.detector.detector)("default")
        retry.detector.detection_size = 1536
        second = await detect(self, retry, ctx)
    except Exception as exc:  # CTD's lines alone, as before
        print(f"Second detector skipped: {type(exc).__name__}", flush=True)
        return textlines, mask_raw
    if not second or not second[0] or second[1] is None:
        return textlines, mask_raw
    import cv2
    other = np.asarray(second[1])
    if other.shape[:2] != np.asarray(mask_raw).shape[:2]:  # its mask comes at its own detection size
        other = cv2.resize(other, (np.asarray(mask_raw).shape[1], np.asarray(mask_raw).shape[0]),
                           interpolation=cv2.INTER_NEAREST)
    if other.shape != np.asarray(mask_raw).shape:
        return textlines, mask_raw
    lines = [line for line in second[0] if getattr(line, "direction", "h") == "h"]
    gray = cv2.cvtColor(np.asarray(ctx.img_rgb), cv2.COLOR_RGB2GRAY)
    added = missed_lines([_box(line.pts) for line in lines], mask_raw, gray)
    if added:  # only their own pixels: the second mask is coarser and would join the lines of a bubble
        mask_raw = np.asarray(mask_raw).copy()
        for i in added:
            x0, y0, x1, y1 = (max(0, int(v)) for v in _box(lines[i].pts))
            mask_raw[y0:y1, x0:x1] = np.maximum(mask_raw[y0:y1, x0:x1], other[y0:y1, x0:x1])
    print(f"Second detector: {len(added)} line(s) added", flush=True)
    return textlines + [lines[i] for i in added], mask_raw


TILT_KEPT = 5.0   # degrees: a line tilted more than this keeps its tilted quad after the line repair...
TILT_SAME = 0.8   # ...when the repaired box and the quad's box cover this share of each other
TILT_ROOM = 0.5   # line heights: a tilted speech over the drawing is lettered this far past its lines (its halo)
SQUARE_VERTICAL = 1.5  # a "vertical" detector box at most this many times taller than wide is also checked for lines


def repair_textlines(original_detect):
    """Give every lettered line of the detector mask its own box before OCR.

    Short tests (Grand Blue 87 pp. 3/7/9, TBATE 236 pp. 1/6): the pixel mask
    covered the line, but no line box did, so the line stayed in English.
    """
    async def detect(self, config, ctx):
        result = await original_detect(self, config, ctx)
        if not result or result[1] is None:
            return result
        textlines, mask_raw, mask = list(result[0] or []), result[1], result[2]
        import cv2
        import numpy as np
        from quality import repair_lines, _box, _covered
        from manga_translator.utils import Quadrilateral
        image = getattr(ctx, "img_rgb", None)
        if image is not None and np.asarray(mask_raw).shape[:2] != np.asarray(image).shape[:2]:
            return result
        textlines, mask_raw = await second_opinion(original_detect, self, config, ctx, textlines, mask_raw)
        horizontal = [i for i, line in enumerate(textlines) if getattr(line, "direction", "h") == "h"]
        boxes = [_box(textlines[i].pts) for i in horizontal]
        ctx.mangalate_detector_lines = [list(_box(line.pts)) for line in textlines]  # --diagnostics only
        # Letters inside a flat interior count even where the detector mask missed them.
        from quality import bubble_glyphs, NEAR_LINES
        seen = np.asarray(mask_raw) > 127
        if image is not None:
            for box in boxes:
                seen = seen | bubble_glyphs(np.asarray(image), box, box[3] - box[1], near=NEAR_LINES)
        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY) if image is not None else None
        # Lines rebuilt to read a speech over the drawing (an edge line, a box cut at a valley) in
        # both modes: the owner chose to translate such a speech even preserving the art, where the
        # drawing behind it may come out smeared (Manga teste p4 "IF I WIN... IN DEBT.").
        rebuild = True
        # The letters of a turned line beside the text are not the text's: crossing the rows of two
        # lines, they hid the blank row between them, and the pair stayed one box the OCR dropped
        # (Manga teste 2 p8: "SOME- / -WHERE?" beside "ARE YOU ALRIGHT?" turned).
        from quality import without_columns
        seen = without_columns(seen, [_box(line.pts) for i, line in enumerate(textlines) if i not in set(horizontal)])
        # The boxes of a tilted paragraph's lines lie over each other like a line and its glow: they
        # are one line only when they overlap as boxes of one line do (quality._same_box).
        from quality import line_tilt
        slanted = {k: np.asarray(textlines[i].pts).reshape(4, 2).tolist() for k, i in enumerate(horizontal)
                   if abs(line_tilt([textlines[i].pts]) or 0.0) > TILT_KEPT}
        repaired, changes = repair_lines(seen.astype(np.uint8) * 255, boxes, gray, rebuild, slanted)
        # A box the detector called vertical but about as tall as wide may hold short lines of a
        # narrow bubble ("CON- / DOMS / ?!", Grand Blue 106 p22).  It is tried on its own: when it
        # splits into lines, they replace it; otherwise it stays as it was and changes nothing around
        # it (One Piece 1161 p4: checked with its neighbour, it took the neighbour's lines).
        unfolded = set()
        for i, line in enumerate(textlines):
            pts = np.asarray(line.pts)
            if getattr(line, "direction", "h") == "h" or np.ptp(pts[:, 1]) > SQUARE_VERTICAL * np.ptp(pts[:, 0]):
                continue
            box = _box(line.pts)
            try:
                trial, trial_changes = repair_lines(seen.astype(np.uint8) * 255, boxes + [box], gray, rebuild, slanted)
            except Exception as exc:  # the vertical box stays as it was
                print(f"Square box check skipped: {type(exc).__name__}", flush=True)
                continue
            parts = [part for part, source in trial if source == len(boxes)]
            if len(parts) >= 2 and any(kind == "split" and before == box for kind, before, _ in trial_changes):
                # Its lines replace it.  A line another detector box already holds is not read twice;
                # a line found only in the mask (often cut short: a lone "?!") gives way to its line.
                boxed = [part for part, source in repaired if source is not None]
                parts = [part for part in parts if _covered(part, boxed) < 0.5]
                repaired = [(b, source) for b, source in repaired
                            if source is not None or not any(_covered(b, [part]) >= 0.5 for part in parts)]
                unfolded.add(i)
                repaired.extend((part, None) for part in parts)
                changes.append(("split", box, parts))
        ctx.mangalate_line_repairs = [{"tipo": kind, "antes": before, "depois": after} for kind, before, after in changes]
        # One box across two columns of text in the same bubble is cut at the gutter.
        if image is not None:
            from quality import column_cuts
            try:
                gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
                cuts = column_cuts(gray, [box for box, _ in repaired])
            except Exception as exc:  # never lose a page over this
                print(f"Column check skipped: {type(exc).__name__}", flush=True)
                cuts = {}
            for i in sorted(cuts, reverse=True):
                (x0, y0, x1, y1), source = repaired[i]
                gx0, gx1 = cuts[i]
                parts = [(x0, y0, gx0, y1), (gx1, y0, x1, y1)]
                repaired[i:i + 1] = [(part, source) for part in parts]
                changes.append(("column", (x0, y0, x1, y1), parts))
            # One box across two paragraphs side by side (a bubble and the text on the page beside it).
            from quality import block_cuts
            try:
                cuts = block_cuts(np.asarray(mask_raw), [box for box, _ in repaired])
            except Exception as exc:  # never lose a page over this
                print(f"Block check skipped: {type(exc).__name__}", flush=True)
                cuts = {}
            for i in sorted(cuts, reverse=True):
                (x0, y0, x1, y1), source = repaired[i]
                parts = [(a, y0, b, y1) for a, b in cuts[i]]
                repaired[i:i + 1] = [(part, source) for part in parts]
                changes.append(("column", (x0, y0, x1, y1), parts))
            # One box across two bubbles that touch, a word in each.
            from quality import gap_cuts
            try:
                cuts = gap_cuts(np.asarray(mask_raw), gray, [box for box, _ in repaired])
            except Exception as exc:  # never lose a page over this
                print(f"Gap check skipped: {type(exc).__name__}", flush=True)
                cuts = {}
            for i in sorted(cuts, reverse=True):
                (x0, y0, x1, y1), source = repaired[i]
                parts = cuts[i]
                repaired[i:i + 1] = [(part, source) for part in parts]
                changes.append(("column", (x0, y0, x1, y1), parts))
            # One box over two speeches side by side in letters of very different sizes (a small
            # aside in a lobe of the bubble beside the big letters).
            from quality import size_cuts
            try:
                cuts = size_cuts(gray, [box for box, _ in repaired])
            except Exception as exc:  # never lose a page over this
                print(f"Size check skipped: {type(exc).__name__}", flush=True)
                cuts = {}
            for i in sorted(cuts, reverse=True):
                box, source = repaired[i]
                repaired[i:i + 1] = [(part, source) for part in cuts[i]]
                changes.append(("column", box, cuts[i]))
        # Small white bubbles the detector did not see at all.
        scanned = []
        if image is not None:
            from quality import bubble_text_lines, scanned_line
            try:
                scanned = bubble_text_lines(np.asarray(image), [_box(line.pts) for line in textlines])
            except Exception as exc:  # never lose a page over this
                print(f"Bubble scan skipped: {type(exc).__name__}", flush=True)
        ctx.mangalate_scanned = [bubble for bubble, _, _ in scanned]
        ctx.mangalate_scanned_rows = [len(rows) for _, rows, _ in scanned]
        if scanned:
            mask_raw = np.asarray(mask_raw).copy()
            for bubble, rows, letters in scanned:
                mask_raw[cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 255
                for row in rows:
                    line = scanned_line(row, bubble)
                    changes.append(("bubble", None, line))
                    repaired.append((line, None))
            print(f"Bubble scan: {len(scanned)} bubble(s) at {ctx.mangalate_scanned}", flush=True)
        if not changes:
            return result
        # Letters of a tall vertical line are not lines of their own: added one by one, they cut a
        # margin label into loose letters, each read and lettered apart (Manga teste 2 p3, p8).
        # The line stays whole and is read turned (read_sideways).
        from quality import letters_of_columns
        repaired = letters_of_columns(repaired, [_box(line.pts) for i, line in enumerate(textlines)
                                                 if i not in set(horizontal) and i not in unfolded])
        lines = [line for i, line in enumerate(textlines) if i not in set(horizontal) and i not in unfolded]
        # A tilted line keeps its tilted quad when the repair only joined or trimmed it: two detector
        # boxes over one slanted line were joined into a level box, and the OCR read the level box
        # as noise and dropped it (Manga teste 2 p2).
        from quality import _overlap_share, line_tilt

        def tilt(i):
            return abs(line_tilt([textlines[i].pts]) or 0.0)
        tilted = [i for i in horizontal if tilt(i) > TILT_KEPT]
        used = set()
        for box, source in repaired:
            original = textlines[horizontal[source]] if source is not None else None
            if original is not None and box == boxes[source]:
                used.add(horizontal[source])
                lines.append(original)
                continue
            same = [i for i in tilted if i not in used
                    and min(_overlap_share(box, _box(textlines[i].pts)), _overlap_share(_box(textlines[i].pts), box)) >= TILT_SAME]
            if same:
                keep = max(same, key=tilt)
                used.add(keep)
                lines.append(textlines[keep])
                continue
            x0, y0, x1, y1 = box
            pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.int64)
            lines.append(Quadrilateral(pts, "", original.prob if original is not None else 1.0))
        split = sum(1 for kind, _, _ in changes if kind == "split")
        scan = sum(1 for kind, _, _ in changes if kind == "bubble")
        column = sum(1 for kind, _, _ in changes if kind == "column")
        fit = sum(1 for kind, before, _ in changes if kind in ("fit", "refit", "valley") or kind == "edge" and before)
        same = sum(1 for kind, _, _ in changes if kind == "same")
        print(f"Line repair: split={split} added={len(changes) - split - scan - column - fit - same} scanned={scan} "
              f"column_cuts={column} fitted={fit} same_line={same}", flush=True)
        return (lines, mask_raw, mask) + tuple(result[3:])
    return detect


def _line_size(region):
    """Height of a region's lines; for letters stacked one per row, the width of the column."""
    import numpy as np
    from quality import stacked
    lines = [np.asarray(l, float).reshape(4, 2) for l in region.lines]
    if not lines:
        return float(region.font_size)
    if stacked(lines):
        return float(np.median([np.ptp(l[:, 0]) for l in lines]))
    return float(np.median([np.linalg.norm(l[3] - l[0]) for l in lines]))


def bubble_layout(rendering, text_render):
    """Replace the engine's 'fit to the original text box' with 'fit to the bubble'.

    See lettering.py.  Regions without a usable bubble keep the engine's own
    sizing and drawing.
    """
    import numpy as np
    import lettering
    from quality import has_cjk, stacked
    original_resize = rendering.resize_regions_to_font_size
    original_render = rendering.render

    def horizontal(region):
        direction = getattr(region, "_direction", None) or region.direction
        return direction in ("horizontal", "h") or (direction == "auto" and region.horizontal)

    def line_height(region):
        heights = [float(np.linalg.norm(np.asarray(l[3]) - np.asarray(l[0]))) for l in region.lines]
        return float(np.median(heights)) if heights else float(region.font_size)

    def resize(img, text_regions, font_size_fixed, font_size_offset, font_size_minimum):
        points = original_resize(img, text_regions, font_size_fixed, font_size_offset, font_size_minimum)
        if font_size_fixed is not None:
            return points
        minimum = font_size_minimum if font_size_minimum and font_size_minimum > 0 else round((img.shape[0] + img.shape[1]) / 200)
        boxes = [tuple(int(v) for v in r.xyxy) for r in text_regions]
        planned = 0
        for i, region in enumerate(text_regions):
            region.mangalate_plan = None
            region.mangalate_shaped = None
            from quality_text import plain_width
            text = plain_width(region.get_translation_for_rendering())  # a "～" kept from the OCR is no Japanese
            turn = getattr(region, "mangalate_turn", None)
            if text and not has_cjk(text) and turn in ("cw", "ccw"):
                # A line written turned (a margin label, a sign): lettered turned the same way.
                try:
                    shaped = turned_plan(img, region, turn, boxes, i, text, max(8, round(minimum * 0.6)),
                                         font_size_offset or 0)
                except Exception as exc:  # the engine's drawing
                    print(f"Turned layout skipped: {type(exc).__name__}", flush=True)
                    shaped = None
                if shaped is not None:
                    region.mangalate_shaped = shaped
                    region.font_size = shaped["size"]
                    x0, y0, x1, y1 = shaped["box"]
                    points[i] = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.int64)
                    planned += 1
                    continue
            background = getattr(region, "mangalate_background", None) or {}
            arc = getattr(region, "mangalate_arc", None)
            if text and not has_cjk(text) and turn == "arc" and arc:
                # A line along a curve: each letter of the translation on the same curve (Manga teste 2 p3).
                try:
                    shaped = lettering.plan_arc(arc["centres"], arc["height"], text, lettering.art_font(),
                                                max(8, round(minimum * 0.6)))
                except Exception as exc:  # the engine's drawing
                    print(f"Arc layout skipped: {type(exc).__name__}", flush=True)
                    shaped = None
                if shaped is not None:
                    region.mangalate_shaped = shaped
                    region.font_size = shaped["size"]
                    x0, y0, x1, y1 = shaped["box"]
                    points[i] = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.int64)
                    planned += 1
                    continue
            if text and not has_cjk(text) and background.get("sobre_arte") and turn is None and not stacked(region.lines):
                # Over the drawing, a tilted line, or a caption drawn as a sticker: lettered at the
                # same tilt (Manga teste 2 p2), the sticker in the impact face of its capitals.
                from quality import line_tilt
                angle = line_tilt(region.lines) or 0.0
                if background.get("letreiro") or abs(angle) > TILT_KEPT:
                    try:
                        shaped = tilted_plan(img, region, i, text, max(8, round(minimum * 0.6)), font_size_offset or 0, angle)
                    except Exception as exc:  # the plans of a level speech
                        print(f"Tilted layout skipped: {type(exc).__name__}", flush=True)
                        shaped = None
                    if shaped is not None:
                        region.mangalate_shaped = shaped
                        region.font_size = shaped["size"]
                        x0, y0, x1, y1 = shaped["box"]
                        points[i] = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.int64)
                        planned += 1
                        continue
            if text and not has_cjk(text) and stacked(region.lines):
                # Letters stacked one per row in a tall bubble ("GUYS!"): the translation too.  Over
                # the drawing, in a halo, in the impact face of such words (Manga teste 2 p11).
                over = (getattr(region, "mangalate_background", None) or {}).get("sobre_arte")
                shout = getattr(region, "mangalate_shout", False)
                try:
                    font = lettering.shout_font() if shout else lettering.art_font(stacked=True) if over else lettering.font_file()
                    plan = lettering.plan_stacked(boxes[i], text, font, max(8, round(minimum * 0.6)), compact=bool(over or shout))
                except Exception as exc:  # never lose a page over the nicer layout
                    print(f"Stacked layout skipped: {type(exc).__name__}", flush=True)
                    plan = None
                if plan is not None:
                    region.mangalate_shaped = plan
                    region.font_size = plan["size"]
                    x0, y0, x1, y1 = plan["box"]
                    points[i] = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.int64)
                    planned += 1
                    continue
            if not text or not horizontal(region) or has_cjk(text):
                continue
            window = getattr(region, "mangalate_window", None)
            if (getattr(region, "mangalate_background", None) or {}).get("kind") == "janela" and window:
                try:
                    shaped = window_plan(img, region, window, text, boxes[:i] + boxes[i + 1:],
                                         max(8, round(minimum * 0.6)), font_size_offset or 0)
                except Exception as exc:  # the region goes on to the plans of a bubble
                    print(f"Window layout skipped: {type(exc).__name__}", flush=True)
                    shaped = None
                if shaped is not None:
                    region.mangalate_shaped = shaped
                    region.font_size = shaped["size"]
                    x0, y0, x1, y1 = shaped["box"]
                    points[i] = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.int64)
                    planned += 1
                    continue
            def layout(size, width, height, text=text, lang=region.target_lang):
                return text_render.calc_horizontal(size, text, width, height, lang, False)
            face = lettering.font_file()
            if (getattr(region, "mangalate_background", None) or {}).get("sobre_arte") and face:
                # Bold capitals with a halo over the drawing (classify_regions measured them on the
                # page): bold, narrow capitals, as big as they were.
                if getattr(region, "mangalate_heavy", False):
                    face, text = lettering.art_font(stacked=True), text.upper()
            others = boxes[:i] + boxes[i + 1:]
            page = img
            hull = None
            if (getattr(region, "mangalate_background", None) or {}).get("kind") == "tracos":
                # Strokes of the drawing still cross where the letters were: plan as if the
                # block were paper (quality.paper_under), so the text keeps its room.
                try:
                    import cv2
                    from quality import paper_under
                    _, colour = paper_under(img, region.lines, line_height(region))
                    hull = cv2.convexHull(np.concatenate([np.asarray(l, np.int32).reshape(-1, 2) for l in region.lines]))
                    page = img.copy()
                    cv2.fillPoly(page, [hull.reshape(-1, 1, 2)], tuple(int(c) for c in colour))
                except Exception as exc:  # plan on the page as it is
                    print(f"Stroke room skipped: {type(exc).__name__}", flush=True)
                    page = img
            try:
                shaped = lettering.plan_shaped(page, boxes[i], others, text, face,
                                               line_height(region), max(8, round(minimum * 0.6)),
                                               offset=font_size_offset or 0)
            except Exception as exc:  # never lose a page over the nicer layout
                print(f"Shaped layout skipped: {type(exc).__name__}", flush=True)
                shaped = None
            if hull is not None and (shaped is None or shaped["size"] < lettering.TONE_BELOW * line_height(region)):
                # Letters cleaned one by one in a bubble of screentone: the room is the bubble the
                # ink closes, the letters no bigger than the original plus the reader's offset
                # (lettering.toned_page).
                try:
                    toned = lettering.toned_page(img, boxes[i], hull)
                    roomy = toned is not None and lettering.plan_shaped(
                        toned, boxes[i], others, text, face, line_height(region),
                        max(8, round(minimum * 0.6)), offset=font_size_offset or 0, scale=1.0)
                    if roomy and (shaped is None or roomy["size"] > shaped["size"]):
                        shaped = roomy
                except Exception as exc:  # keep the plan of the cleaned patch
                    print(f"Toned bubble skipped: {type(exc).__name__}", flush=True)
            light = getattr(region, "mangalate_light", None)
            if light and (getattr(region, "mangalate_background", None) or {}).get("kind") == "interior" \
                    and face:
                # Light letters in a blot of ink: its halftone and ragged edge leave no flat patch
                # around them, and the room was a sliver of it or none (Manhwa teste p3, p10, p20,
                # p62, p69: letters at half the original size, or the engine's Arial).  The room is
                # the whole blot, smoothed (lettering.dark_room); the size aims at the original capitals.
                try:
                    target = light["letters"] / lettering.capital_share(face)
                    if shaped is None or shaped["size"] < lettering.BLOCK_BELOW * target:
                        room = lettering.dark_room(img, light["ground"], line_height(region), boxes[i])
                        filled = lettering.plan_shaped(
                            room, boxes[i], others, text, face, line_height(region),
                            max(8, round(minimum * 0.6)), offset=font_size_offset or 0,
                            scale=target / line_height(region))
                        if filled and (shaped is None or filled["size"] > shaped["size"]):
                            filled["fg"], filled["bg"] = light["fg"], light["ground"]
                            shaped = filled
                except Exception as exc:  # keep the plan of the flat patch
                    print(f"Dark room skipped: {type(exc).__name__}", flush=True)
            area = getattr(region, "mangalate_halo_area", None)
            if (hull is not None and getattr(region, "mangalate_halo", None) is not None
                    and area is not None and area.shape == img.shape[:2]):
                # Speech with a halo over the drawing: short last lines narrow the hull, and the
                # letters shrank (Manga teste p15: 9 px for 12).  The room is where the original
                # letters and their halo were (speed.paint_halos), closed between words and lines,
                # and the rest of the rectangle of the lines where no stroke of the drawing is (a
                # wall, the sky); the strokes inside it (an eyebrow, an arm) bound it, and the
                # plan's margin keeps the letters and their halo off them.  The size aims at the original
                # capitals (line boxes reach a few pixels past them; capped at the box, they came
                # out at three quarters), never past them.  Without a halo of its own, black
                # letters past the hull would land on the drawing.
                letters = getattr(region, "mangalate_letters", None)
                try:
                    import cv2
                    target = line_height(region)
                    if letters:
                        target = min(letters / lettering.capital_share(face),
                                     lettering.SHAPED_MAX_SCALE * target)
                    if shaped is None or shaped["size"] < lettering.BLOCK_BELOW * target:
                        margin = max(lettering.MIN_MARGIN, int(round(line_height(region) * lettering.SHAPED_MARGIN)))
                        close = 2 * int(round(line_height(region) / 2)) + 1
                        room = cv2.morphologyEx(area.astype(np.uint8), cv2.MORPH_CLOSE,
                                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
                        # The plan keeps a margin inside its room: grown by it, the letters reach
                        # the edge of the old halo, as the original ones did.
                        room = cv2.dilate(room, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) > 0
                        x0, y0, x1, y1 = (int(round(v)) for v in boxes[i])
                        grown = (max(0, x0 - margin), max(0, y0 - margin),
                                 min(img.shape[1] - 1, x1 + margin), min(img.shape[0] - 1, y1 + margin))
                        inside = np.zeros(room.shape, bool)
                        inside[grown[1]:grown[3] + 1, grown[0]:grown[2] + 1] = True
                        gray = cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]), cv2.COLOR_RGB2GRAY)
                        # Grown by 2 px: the room's fill closes holes of 5 px, and a thin stroke
                        # (a line of hatching) would vanish into it.
                        ink = cv2.dilate((gray < lettering.TONE_DARK).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        room |= inside & ~ink
                        # Only the room: past it, paper joined across a stroke the margin covered
                        # (the edge of a sign and the ground under it, GB 106 p6).
                        block = np.zeros_like(img)
                        block[room] = tuple(int(c) for c in region.mangalate_halo)
                        filled = lettering.plan_shaped(
                            block, grown, others, text, face, line_height(region),
                            max(8, round(minimum * 0.6)), offset=font_size_offset or 0,
                            scale=target / line_height(region))
                        if filled and (shaped is None or filled["size"] > shaped["size"]):
                            shaped = filled
                except Exception as exc:  # keep the plan of the hull
                    print(f"Block room skipped: {type(exc).__name__}", flush=True)
            if shaped is not None:
                region.mangalate_shaped = shaped
                region.font_size = shaped["size"]
                x0, y0, x1, y1 = shaped["box"]
                points[i] = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.int64)
                planned += 1
                continue
            try:
                plan = lettering.plan(page, boxes[i], others, text, layout,
                                      line_height(region) + 0, max(8, round(minimum * 0.6)),
                                      offset=font_size_offset or 0)
            except Exception as exc:  # never lose a page over the nicer layout
                print(f"Bubble layout skipped: {type(exc).__name__}", flush=True)
                plan = None
            if plan is None:
                continue
            size, (x0, y0, x1, y1) = plan
            region.mangalate_plan = plan
            region.font_size = size
            points[i] = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.int64)
            planned += 1
        print(f"Bubble layout: {planned} of {len(text_regions)} regions fitted to the bubble", flush=True)
        return points

    def turned_plan(img, region, turn, boxes, i, text, minimum, offset):
        """The plan of a turned block, made on the page turned so it reads left to right; drawn on
        the page turned the same way (draw).  Its line height is the width of its columns."""
        from quality import turn_page, turn_box, unturn_box
        page = turn_page(np.asarray(img)[:, :, :3], turn)
        box = turn_box(boxes[i], turn, img.shape)
        others = [turn_box(b, turn, img.shape) for k, b in enumerate(boxes) if k != i]
        widths = [float(np.ptp(np.asarray(l)[:, 0])) for l in region.lines]
        size = float(np.median(widths)) if widths else float(region.font_size)
        # The room is the band of its lines, a margin around it, reaching along the line onto the
        # paper beside it (a margin label sits in a strip as narrow as its letters: planned in the
        # strip, they came out at half the size).  The letters as tall as the original capitals.
        import cv2
        gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
        x0, y0, x1, y1 = box
        crop = gray[max(0, y0):y1, max(0, x0):x1] < 128
        rows = np.flatnonzero(crop.any(axis=1))
        capitals = float(rows[-1] - rows[0] + 1) if len(rows) else size
        margin = max(lettering.MIN_MARGIN, int(round(size * lettering.SHAPED_MARGIN)))
        reach = int(round(TURNED_REACH * (x1 - x0)))
        room = np.zeros_like(page)
        H, W = gray.shape
        # The reach stops at a frame across the band (the portrait at the end of a margin note,
        # Manga teste 2 p4: the translation ran on over the drawing inside it).
        from quality import ruled_rows
        walls = np.flatnonzero(ruled_rows(gray[max(0, y0):y1, :].T, 0, max(1, y1 - max(0, y0))))
        before, after = walls[walls < x0], walls[walls >= x1]
        start = max(0, x0 - reach, int(before.max()) + 1 if len(before) else 0)
        end = min(W, x1 + reach + 1, int(after.min()) if len(after) else W)
        band = (slice(max(0, y0 - margin), min(H, y1 + margin + 1)), slice(start, end))
        paper = gray[band] >= lettering.TONE_DARK
        paper[:, max(0, x0 - band[1].start - margin):x1 - band[1].start + margin + 1] = True
        room[band][paper] = 255
        target = capitals / lettering.capital_share(lettering.font_file())
        # A neighbour ending at the band (a title along a curve beside a margin note, p3) leaves
        # its margin clear: reaching into it, it cut the band in two (lettering.clear_of).
        others = lettering.clear_of(box, others, margin)
        shaped = lettering.plan_shaped(room, box, others, text, lettering.font_file(), size, minimum, offset=offset,
                                       scale=target / size)
        if shaped is None:
            return None
        shaped["rotate"] = turn
        shaped["box"] = unturn_box(shaped["box"], turn, img.shape)
        return shaped

    def tilted_plan(img, region, i, text, minimum, offset, angle):
        """The plan of a speech over the drawing written tilted, made on the page turned level around
        its lines and drawn turned back (draw).  The room is where its letters and halo were
        (speed.paint_halos), closed between words and lines, and the rectangle of its lines; the
        letters as tall as the original capitals, in the impact face for a sticker caption."""
        import cv2
        from quality import _quads_height, letter_height
        h, w = img.shape[:2]
        quads = [np.asarray(q, np.float32).reshape(4, 2) for q in region.lines]
        centre = np.concatenate(quads).mean(axis=0)
        matrix = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle, 1.0)
        level = [cv2.transform(q.reshape(-1, 1, 2), matrix).reshape(4, 2) for q in quads]
        pts = np.concatenate(level)
        box = (int(pts[:, 0].min()), int(pts[:, 1].min()), int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max())))
        size = _quads_height(quads)
        room = np.zeros((h, w), np.uint8)
        pad = int(round(TILT_ROOM * size))  # the halo reached past the lines; the plan keeps its margin inside
        room[max(0, box[1] - pad):box[3] + pad + 1, max(0, box[0] - pad):box[2] + pad + 1] = 1
        area = getattr(region, "mangalate_halo_area", None)
        if area is not None and area.shape == (h, w):
            close = 2 * int(round(size / 2)) + 1
            turned = cv2.warpAffine(area.astype(np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST)
            room |= cv2.morphologyEx(turned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
        block = np.zeros_like(np.asarray(img)[:, :, :3])
        block[room > 0] = 255
        sticker = getattr(region, "mangalate_sticker", None)
        font = lettering.art_font() if sticker else lettering.font_file()
        level_page = cv2.warpAffine(np.ascontiguousarray(np.asarray(img)[:, :, :3]), matrix, (w, h),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        capitals = letter_height(level_page, level) or size * lettering.capital_share(font)
        target = min(capitals / lettering.capital_share(font), lettering.SHAPED_MAX_SCALE * size)
        shaped = lettering.plan_shaped(block, box, [], text, font, size, minimum, offset=offset, scale=target / size)
        if shaped is None:
            return None
        inverse = cv2.invertAffineTransform(matrix)
        x0, y0, x1, y1 = shaped["box"]
        corners = cv2.transform(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2), inverse).reshape(-1, 2)
        shaped["turn"] = inverse
        shaped["box"] = (int(corners[:, 0].min()), int(corners[:, 1].min()),
                         int(np.ceil(corners[:, 0].max())), int(np.ceil(corners[:, 1].max())))
        if sticker:  # light capitals in their dark outline, as the original
            shaped["fg"], shaped["bg"] = sticker
        return shaped

    def window_plan(img, region, window, text, others, minimum, offset):
        """A system window: the room is the inside of its frame, the letters in its condensed sans
        (lettering.window_font), in capitals when the original is, as tall as the original capitals."""
        import re
        font = lettering.window_font()
        source = str(getattr(region, "text", "") or "")
        if re.search(r"[A-Za-z]", source) and not re.search(r"[a-z]", source):
            text = text.upper()
        import cv2
        from quality import WINDOW_FRAME_LIGHT, WINDOW_LIGHTER
        box = tuple(int(v) for v in region.xyxy)
        turn = window.get("matrix")
        if turn is not None:
            # A tilted window (quality.tilted_window): planned with the page turned straight, its
            # letters turned back when drawn; the room is its frame alone.
            h, w = img.shape[:2]
            img = cv2.warpAffine(np.ascontiguousarray(img[:, :, :3]), np.asarray(turn, np.float32), (w, h),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pts = cv2.transform(np.asarray(region.lines, np.float32).reshape(-1, 1, 2),
                                np.asarray(turn, np.float32)).reshape(-1, 2)
            box = (int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max()))
            others = []
        rx0, ry0, rx1, ry1 = (int(v) for v in window["rect"])
        body = np.asarray(window["body"], np.uint8)
        room = np.empty_like(img[:, :, :3])
        room[:] = 255 - body  # nothing outside the frame is room
        room[max(0, ry0):max(0, ry1 + 1), max(0, rx0):max(0, rx1 + 1)] = body
        # Nor what stays light in the cleaned window: its buttons in a corner (Manhwa teste p51).
        gray = cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]), cv2.COLOR_RGB2GRAY)
        ground = float(np.dot(body, (0.299, 0.587, 0.114)))
        light = cv2.dilate((gray >= max(WINDOW_FRAME_LIGHT, ground + WINDOW_LIGHTER)).astype(np.uint8),
                           np.ones((5, 5), np.uint8)) > 0
        room[light] = 255 - body
        size = line_height(region)
        target = window["letters"] / lettering.capital_share(font)
        shaped = lettering.plan_shaped(room, box, others, text, font, size, minimum, offset=offset, scale=target / size)
        if shaped is not None and turn is not None:
            # The box on the page (what the engine and seams.region_box read) bounds the turned block.
            x0, y0, x1, y1 = shaped["box"]
            corners = cv2.transform(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2),
                                    np.asarray(window["inverse"], np.float32)).reshape(-1, 2)
            shaped["turn"] = window["inverse"]
            shaped["box"] = (int(corners[:, 0].min()), int(corners[:, 1].min()),
                             int(np.ceil(corners[:, 0].max())), int(np.ceil(corners[:, 1].max())))
        return shaped

    def render(img, region, dst_points, hyphenate, line_spacing, disable_font_border):
        halo = getattr(region, "mangalate_halo", None)
        if halo is not None:
            # Speech over the drawing: the art was drawn back under the old letters
            # (speed.paint_halos), and the translation gets a halo of its own, as the original had.
            try:
                from quality import halo_cloud
                probe = draw(img.copy(), region, dst_points, hyphenate, line_spacing, disable_font_border)
                letters = np.abs(np.asarray(probe).astype(np.int16) - img.astype(np.int16)).max(axis=2) > 0
                img[halo_cloud(letters, region.font_size)] = halo
            except Exception as exc:  # the text is still drawn, without its halo
                print(f"Halo skipped: {type(exc).__name__}", flush=True)
        return draw(img, region, dst_points, hyphenate, line_spacing, disable_font_border)

    def draw(img, region, dst_points, hyphenate, line_spacing, disable_font_border):
        shaped = getattr(region, "mangalate_shaped", None)
        window = getattr(region, "mangalate_window", None)
        if shaped is not None and window and (getattr(region, "mangalate_background", None) or {}).get("kind") == "janela":
            if shaped.get("turn") is None:
                return lettering.draw_shaped(img, shaped, window["fg"], None)  # the colour of its letters, no outline
            # A tilted window: the letters drawn straight, as a coverage, and turned back onto the page.
            import cv2
            h, w = img.shape[:2]
            cover = np.zeros((h, w, 3), np.uint8)
            lettering.draw_shaped(cover, shaped, (255, 255, 255), None)
            alpha = cv2.warpAffine(cover[:, :, 0], np.asarray(shaped["turn"], np.float32), (w, h),
                                   flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255.0
            fg = np.asarray(window["fg"], np.float32)
            img[:, :, :3] = np.clip(img[:, :, :3] * (1 - alpha) + fg * alpha, 0, 255).astype(np.uint8)
            return img
        if shaped is not None and shaped.get("arc"):
            fg, bg = rendering.fg_bg_compare(*region.get_font_colors())
            return lettering.draw_arc(img, shaped, fg, None if disable_font_border else bg)
        if shaped is not None and shaped.get("turn") is not None:
            # A tilted speech (tilted_plan): drawn level on a layer, turned back onto the page.
            import cv2
            h, w = img.shape[:2]
            if shaped.get("fg") is not None:
                fg, bg = shaped["fg"], shaped["bg"]
            else:
                fg, bg = rendering.fg_bg_compare(*region.get_font_colors())
            bg = None if disable_font_border else bg
            colour, cover = np.zeros((h, w, 3), np.uint8), np.zeros((h, w, 3), np.uint8)
            lettering.draw_shaped(colour, shaped, fg, bg)  # over black: its colours times their cover
            lettering.draw_shaped(cover, shaped, (255, 255, 255), None if bg is None else (255, 255, 255))
            inverse = np.asarray(shaped["turn"], np.float32)
            colour = cv2.warpAffine(colour, inverse, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32)
            alpha = cv2.warpAffine(cover[:, :, 0], inverse, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255.0
            img[:, :, :3] = np.clip(img[:, :, :3] * (1 - alpha) + colour, 0, 255).astype(np.uint8)
            return img
        if shaped is not None and shaped.get("rotate"):
            # A turned block: drawn on the page turned so it reads left to right, then turned back.
            from quality import turn_page
            fg, bg = rendering.fg_bg_compare(*region.get_font_colors())
            turned = turn_page(img[:, :, :3], shaped["rotate"])
            lettering.draw_shaped(turned, shaped, fg, None if disable_font_border else bg)
            img[:, :, :3] = turn_page(turned, "ccw" if shaped["rotate"] == "cw" else "cw")
            return img
        if shaped is not None and shaped.get("fg") is not None:  # the measured colours (a blot of ink)
            return lettering.draw_shaped(img, shaped, shaped["fg"], None if disable_font_border else shaped["bg"])
        if shaped is not None:
            fg, bg = rendering.fg_bg_compare(*region.get_font_colors())
            return lettering.draw_shaped(img, shaped, fg, None if disable_font_border else bg)
        plan = getattr(region, "mangalate_plan", None)
        if plan is None:
            return original_render(img, region, dst_points, hyphenate, line_spacing, disable_font_border)
        import cv2
        size, (x0, y0, x1, y1) = plan
        fg, bg = rendering.fg_bg_compare(*region.get_font_colors())
        if disable_font_border:
            bg = None
        box = text_render.put_text_horizontal(size, region.get_translation_for_rendering(), x1 - x0, y1 - y0,
                                              "center", False, fg, bg, region.target_lang, False,
                                              lettering.LINE_SPACING)
        if box is None:
            return img
        h, w = box.shape[:2]
        scale = min(1.0, (x1 - x0) / w, (y1 - y0) / h)
        if scale < 1.0:
            box = cv2.resize(box, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            h, w = box.shape[:2]
        left = (x0 + x1) // 2 - w // 2
        top = (y0 + y1) // 2 - h // 2
        H, W = img.shape[:2]
        cx0, cy0, cx1, cy1 = max(0, left), max(0, top), min(W, left + w), min(H, top + h)
        if cx1 <= cx0 or cy1 <= cy0:
            return img
        part = box[cy0 - top:cy1 - top, cx0 - left:cx1 - left]
        alpha = part[:, :, 3:4].astype(np.float32) / 255.0
        target = img[cy0:cy1, cx0:cx1].astype(np.float32)
        img[cy0:cy1, cx0:cx1] = np.clip(target * (1 - alpha) + part[:, :, :3].astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        return img

    rendering.resize_regions_to_font_size = resize
    rendering.render = render


def keep_clean_copy(original_render):
    """The renderer draws into ctx.img_inpainted; keep the cleaned page for diagnostics."""
    async def render(self, config, ctx):
        image = getattr(ctx, "img_inpainted", None)
        ctx.mangalate_clean = image.copy() if image is not None else None
        lines = []
        try:  # a panel border the cleaning cut where it crossed the text is drawn back after the lettering
            import numpy as np
            from quality import through_lines
            for region in ctx.text_regions or []:
                lines += through_lines(ctx.img_rgb, ctx.mask, region.xyxy, _line_size(region))
        except Exception as exc:  # never lose a page over this
            print(f"Line redraw skipped: {type(exc).__name__}", flush=True)
            lines = []
        result = await original_render(self, config, ctx)
        if lines and ctx.mangalate_clean is not None:
            try:
                from quality import redraw_lines
                result = redraw_lines(result, ctx.mangalate_clean, ctx.mask, lines)
                print(f"Line redraw: {len(lines)} line(s) through the text drawn back", flush=True)
            except Exception as exc:  # never lose a page over this
                print(f"Line redraw skipped: {type(exc).__name__}", flush=True)
        return result
    return render


RESCUE_PROB = 0.01  # a dropped line beside the text is read again down to this (Manga teste 2 p7: a handwritten "BUT THAT'S JUST" at 0.018)
HALO_PROB = 0.2  # a haloed line dropped on the page is kept read on white this surely (the OCR's own bar)


async def read_haloed(self, config, ctx, lines):
    """{id(line): the line read on white} for the lines written over the drawing with a light halo.

    Manga teste p11: the OCR read the streaks of the drawing around the halo as strokes, and the
    speech was translated with the wrong sense.  Those lines are read again on a copy of the page
    where the drawing around their letters is white (quality.halo_reading); the caller keeps the
    surer of the two readings of each line.
    """
    image = getattr(ctx, "img_rgb", None)
    if image is None:
        return {}
    import cv2
    import numpy as np
    from quality import _box, halo_reading, haloed_lines
    horizontal = [line for line in lines if getattr(line, "direction", "h") == "h"]
    boxes = [_box(line.pts) for line in horizontal]
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY)
    picked = [horizontal[i] for i in haloed_lines(gray, boxes)]
    if not picked:
        return {}
    from manga_translator.ocr import dispatch as dispatch_ocr
    from manga_translator.utils import Quadrilateral
    page = halo_reading(np.asarray(image), [_box(line.pts) for line in picked])
    # Copies: the OCR writes its reading on the lines it is given.
    copies = [Quadrilateral(np.asarray(line.pts).copy(), "", 0.0) for line in picked]
    owner = {id(copy): line for copy, line in zip(copies, picked)}
    retry = config.ocr.model_copy(deep=True) if hasattr(config.ocr, "model_copy") else config.ocr
    retry.prob = RESCUE_PROB
    read = await dispatch_ocr(config.ocr.ocr, page, copies, retry, self.device, self.verbose)
    return {id(owner[id(copy)]): copy for copy in read if id(copy) in owner}


TURNED_REACH = 0.15   # a turned block's room reaches this share of its length onto the paper past each end
STACK_SURER = 0.15    # OCR confidence: a stacked reading must beat the turned one by this much
SEED_PROB = 0.1       # OCR confidence: a column grown from one letter is kept read stacked this surely, as speech
SIDEWAYS_TIE = 0.005  # OCR confidence: a turned reading this close to the engine's counts as as sure


def stacked_words(stacked, turned):
    """True when the stacked reading of a column is English words and the turned one is not, or
    the stacked one holds all the letters of the turned one (and more)."""
    import re
    from quality import english_words
    common, _ = english_words()

    def words(text):
        found = re.findall(r"[A-Za-z']+", str(text or ""))
        return bool(found) and all(w.lower() in common or re.sub(r"'s$", "", w.lower()) in common for w in found)

    def letters(text):
        return re.sub(r"[^A-Z]", "", str(text or "").upper())
    if not words(stacked):
        return False
    return not words(turned) or (letters(turned) in letters(stacked) and letters(turned) != letters(stacked))


def _box_key(points):
    from quality import _box
    return tuple(int(v) for v in _box(points))


async def read_sideways(self, config, ctx, lines):
    """{id(lead line): (text, prob, way, members, box, colours)} for blocks of tall vertical lines
    read turned: 'cw' (lines running up the page), 'ccw' (running down) or 'stack' (capitals one
    per row, laid in a row).  ``members`` are the vertical lines of the block, ``box`` the block on
    the page, ``colours`` a reading that carries the OCR's colours.

    The engine reads a vertical box turned one way only, made for Japanese columns: a margin label
    running up the page came out as noise and was cut into letters (Manga teste 2 p3, p8), and
    "MAYBE" stacked in a bubble was read lying down (p2).  Columns side by side (a note of two or
    three lines down the margin, p4, p6) are one block: the detector boxes over them overlap, and
    each read a slice of its neighbours; the block is read line by line on the turned page.  The
    caller keeps the surest reading.
    """
    image = getattr(ctx, "img_rgb", None)
    if image is None:
        return {}
    import cv2
    import numpy as np
    from quality import _box, tall_box, turn_page, turn_box, stacked_row, word_pieces, sideways_blocks, turned_rows, reach_letters, reads_as_speech, stacked_text
    tall = [line for line in lines if getattr(line, "direction", "h") == "v" and tall_box(_box(line.pts))]
    page = np.ascontiguousarray(np.asarray(image)[:, :, :3])
    gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    seeds = stacked_seeds(gray, [line for line in lines if line not in tall])
    ctx.mangalate_seeds = {id(line): letters for line, _, letters in seeds}
    if not tall and not seeds:
        return {}
    from manga_translator.ocr import dispatch as dispatch_ocr
    from manga_translator.utils import Quadrilateral
    retry = config.ocr.model_copy(deep=True) if hasattr(config.ocr, "model_copy") else config.ocr
    retry.prob = RESCUE_PROB
    blocks = sideways_blocks([_box(line.pts) for line in tall]) if tall else []  # [(box, [indices]), ...]
    # Each block reaches over the letters its boxes stopped short of (quality.reach_letters).
    blocks = [(reach_letters(gray, box, float(np.median([_box(tall[m].pts)[2] - _box(tall[m].pts)[0] for m in members]))),
               members) for box, members in blocks]
    for line, column, _ in seeds:  # a column of which the detector boxed one letter: a block of its own
        tall.append(line)
        blocks.append((column, [len(tall) - 1]))
    found = {}

    def keep(k, text, prob, way, colours):
        best = found.get(k)
        if best is None or prob > best[1]:
            found[k] = (text, prob, way, colours)

    for way in ("cw", "ccw"):
        turned = turn_page(page, way)
        turned_gray = turn_page(gray, way)
        copies, owner, counts = [], {}, {}
        for k, (box, _) in enumerate(blocks):
            rows = turned_rows(turned_gray, turn_box(box, way, page.shape))
            pieces = [piece for row in rows for piece in word_pieces(turned_gray, row)]
            counts[k] = len(pieces)
            # In reading order: rows top to bottom, pieces left to right.
            for n, (a, b, c, d) in enumerate(pieces):
                copy = Quadrilateral(np.array([[a, b], [c, b], [c, d], [a, d]], dtype=np.int64), "", 0.0)
                copies.append(copy)
                owner[id(copy)] = (k, n)
        read = {}
        if copies:
            for line in await dispatch_ocr(config.ocr.ocr, turned, copies, retry, self.device, self.verbose):
                if id(line) in owner:
                    k, n = owner[id(line)]
                    read.setdefault(k, {})[n] = line
        for k, parts in read.items():
            if len(parts) < counts[k]:  # a piece unread: the block is not read this way
                continue
            parts = [parts[n] for n in sorted(parts)]
            keep(k, " ".join(str(p.text).strip() for p in parts), float(np.mean([p.prob for p in parts])), way,
                 parts[0])
    for k, (box, members) in enumerate(blocks):
        if len(members) != 1:
            continue
        # Read as it is, and on a copy where only the letters are dark around the column: dark
        # letters with a light halo over the drawing ("HANDS..." over the hair, Manga teste 2 p11)
        # were read with the hair as strokes ("IANDS.").  There the column also reaches the letters
        # of its own size past its box (quality.stacked_reach: the "A" over "MAN'S").
        tries = [(gray, box)]
        try:
            from quality import STACK_REACH, halo_reading, stacked_reach
            reach = int(round(STACK_REACH * (box[2] - box[0])))
            wide = (box[0], max(0, box[1] - reach), box[2], min(gray.shape[0], box[3] + reach))
            clean = cv2.cvtColor(halo_reading(page, [wide]), cv2.COLOR_RGB2GRAY)
            tries.append((clean, stacked_reach(clean, box)))
        except Exception as exc:  # read as it is
            print(f"Stacked halo reading skipped: {type(exc).__name__}", flush=True)
        for source, column in tries:
            row = stacked_row(source, column)
            if row is None:
                continue
            h, w = row.shape
            quad = Quadrilateral(np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.int64), "", 0.0)
            read = await dispatch_ocr(config.ocr.ocr, cv2.cvtColor(row, cv2.COLOR_GRAY2RGB), [quad], retry,
                                      self.device, self.verbose)
            best = found.get(k)
            # Turned letters laid in a row read as some word too: stacked has to be clearly surer
            # (than a turned reading; than the other stacked one, only surer).  As sure, it wins
            # when it reads as words and the turned reading does not, or holds its letters and
            # more (Manga teste 2 p11: "HANDS..." for "IANDS.", "A MAN'S" for "MANS").
            margin = 0.0 if best is not None and best[2] == "stack" else STACK_SURER
            # A column grown from one letter (stacked_seeds) is a stacked word or nothing: read so
            # as a line of speech (its letters put right, quality.stacked_text), the stacked reading
            # wins.  Read turned, its letters are noise.
            seed = id(tall[members[0]]) in ctx.mangalate_seeds
            text = stacked_text(str(read[0].text)) if seed and read else (read[0].text if read else "")
            spoken = seed and read and read[0].prob >= SEED_PROB and reads_as_speech(text) and not (
                best is not None and best[2] == "stack" and reads_as_speech(str(best[0])) and best[1] >= read[0].prob)
            if read and (best is None or read[0].prob > best[1] + margin
                         or best[2] != "stack" and read[0].prob >= best[1] - SIDEWAYS_TIE
                         and stacked_words(read[0].text, best[0])
                         or spoken):
                found[k] = (text, read[0].prob, "stack", read[0])
                blocks[k] = (column, members)
    out = {}
    for k, (text, prob, way, colours) in found.items():
        box, members = blocks[k]
        lead = tall[members[0]]
        if id(lead) in ctx.mangalate_seeds and (way != "stack" or not reads_as_speech(str(text))):
            continue  # one letter's column read as something other than a stacked line of speech: as it was
        out[id(lead)] = (text, prob, way, [tall[m] for m in members], box, colours)
    return out


def stacked_seeds(gray, lines):
    """[(line, column box, letters mask)] for boxes the detector gave one letter of a word stacked
    letter under letter (a shout scrawled down a bubble, Manga teste 2 p5: only the "I" of "MY IPAD!?"
    was boxed, and read "H").  The column grows over the letters of its size above and below it
    (quality.stacked_reach) to STACK_SEED letters or more; read_sideways reads it stacked and keeps
    it only as a line of speech."""
    from quality import STACK_ALONE, STACK_SEED, STACK_SEED_WIDE, _box, letters_alone, letters_box, stacked_letters, stacked_reach
    from quality_text import stacked
    found = []
    for line in lines:
        box = tuple(int(v) for v in _box(line.pts))
        if box[2] - box[0] > STACK_SEED_WIDE * max(1, box[3] - box[1]):
            continue  # a line of letters side by side
        try:
            column = stacked_reach(gray, box)
            count, letters = stacked_letters(gray, column)
        except Exception as exc:  # no column
            print(f"Stacked seed skipped: {type(exc).__name__}", flush=True)
            continue
        if count < STACK_SEED:
            continue
        column = letters_box(letters, column)
        x0, y0, x1, y1 = column
        if not stacked([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]) or letters_alone(gray, column) < STACK_ALONE:
            continue  # not a column, or one cut down the lines of a paragraph
        found.append((line, column, letters))
    return found


async def read_arcs(self, config, ctx, lost):
    """[(line, text, prob, arc)] for dropped lines written along a curve (quality.arc_letters): each
    letter turned upright, laid in a row and read.  Manga teste 2 p3: "CHAPTER 2!!" bent around the
    figure was dropped by the OCR and stayed in English.  Kept when read as surely as the OCR keeps a
    line, as English words."""
    image, raw = getattr(ctx, "img_rgb", None), getattr(ctx, "mask_raw", None)
    if image is None or raw is None or not lost:
        return []
    import cv2
    import numpy as np
    from quality import arc_letters, reads_as_speech
    from manga_translator.ocr import dispatch as dispatch_ocr
    from manga_translator.utils import Quadrilateral
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY)
    raw = np.asarray(raw)
    if raw.shape[:2] != gray.shape:
        raw = cv2.resize(raw, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    retry = config.ocr.model_copy(deep=True) if hasattr(config.ocr, "model_copy") else config.ocr
    retry.prob = RESCUE_PROB
    found = []
    for line in lost:
        arc = arc_letters(gray, raw, line.pts)
        if arc is None:
            continue
        h, w = arc["row"].shape
        quad = Quadrilateral(np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.int64), "", 0.0)
        read = await dispatch_ocr(config.ocr.ocr, cv2.cvtColor(arc["row"], cv2.COLOR_GRAY2RGB), [quad], retry,
                                  self.device, self.verbose)
        if read and read[0].prob >= HALO_PROB and reads_as_speech(str(read[0].text)):
            found.append((line, str(read[0].text), float(read[0].prob), arc))
    return found


# OCR alternatives --------------------------------------------------------------
# The 48px OCR follows five readings of each line at once (a beam search) and keeps the likeliest.
# A line whose reading has a word the list does not know (quality.unknown_words) is searched again
# keeping every reading that ends, and one with fewer unknown words is taken when the OCR found it
# almost as likely: the image chooses between the letters it shows ambiguously ("IROM"/"IRON" at the
# end of a line), the word list only breaks the tie.  A name every reading reads the same is kept.
# Only the first reading of the page's lines chooses, and a dropped line read again beside its
# paragraph (rescue_ocr), which is still its first reading: the other readings again (halo, sideways
# and stacked) pick among their own tries by the text, and keep the engine's.
OCR_CHOICE_MARGIN = 6.0      # natural-log units: an alternative at most e^6 (about 400) times less likely; at 8 right words turn into others
OCR_CHOICE_BEAMS = 5         # readings followed at once, as the engine does
OCR_CHOICE_READINGS = 12     # finished readings compared at most per line
OCR_CHOICE_MIN_CHARS = 3     # letters and digits: a shorter reading is a mark as often as a word (a stroke of the drawing came back "IT")
_OCR_CHOOSING = contextvars.ContextVar("mangalate_ocr_choosing", default=False)


def _token_text(dictionary, ids, end_tok):
    out = []
    for i in ids:
        ch = dictionary[int(i)]
        if int(i) == end_tok or ch == "</S>":
            break
        if ch != "<S>":
            out.append(" " if ch == "<SP>" else ch)
    return "".join(out)


def ocr_alternatives(model, img, width, start_tok=1, end_tok=2, beams=OCR_CHOICE_BEAMS,
                     max_len=255, margin=OCR_CHOICE_MARGIN, readings=OCR_CHOICE_READINGS):
    """(memory, mask, [(text, token ids ending in end_tok, log-probability)...] likeliest first)
    for one line of the 48px OCR (`img` as the engine batches it, padded, of shape 1x3x48xW).

    Unlike the engine's batch search, each reading keeps its own decoder history, and a reading
    that ends leaves the beam for the next one instead of filling it with copies of itself.
    """
    import einops
    import torch
    memory = einops.rearrange(model.backbone(img), "N C 1 W -> N W C")
    mask = torch.zeros(1, memory.size(1), dtype=torch.bool, device=img.device)
    mask[0, (width + 3) // 4 + 2:] = True
    memory = model.encoders(memory, mask)
    size = len(model.decoders) + 1
    cache = torch.zeros(1, size, max_len, model.embd.embedding_dim, device=img.device)
    alive = [([start_tok], 0.0)]
    done = []
    for step in range(max_len - 1):
        count = len(alive)
        last = torch.tensor([[seq[-1]] for seq, _ in alive], device=img.device)
        decoded, cache = model.decoders(model.embd(last), cache, memory.repeat(count, 1, 1),
                                        mask.repeat(count, 1), step)
        logp = model.pred(model.pred1(decoded)).log_softmax(-1)
        values, index = torch.topk(logp, beams, dim=1)
        options = sorted(((score + float(values[j, t]), j, int(index[j, t]))
                          for j, (_, score) in enumerate(alive) for t in range(beams)), reverse=True)
        kept, parents = [], []
        for score, j, token in options:
            if len(kept) >= beams:
                break
            if done and score < done[0][1] - margin:
                break  # scores only fall: nothing below this can come within the margin
            if token == end_tok:
                done.append((alive[j][0][1:] + [token], score))
                done.sort(key=lambda d: -d[1])
                continue
            kept.append((alive[j][0] + [token], score))
            parents.append(j)
        if len(done) >= readings or not kept:
            break
        cache = cache[torch.tensor(parents, device=img.device)]
        alive = kept
    texts = {}
    for ids, score in done:
        text = _token_text(model.dictionary, ids, end_tok)
        if text not in texts:
            texts[text] = (ids, score)
    return memory, mask, [(t, ids, score) for t, (ids, score) in texts.items()]


def _reading_colours(model, memory, mask, ids, start_tok, max_len):
    """The engine's colour predictions along a chosen reading, step by step as in its search."""
    import torch
    cache = torch.zeros(1, len(model.decoders) + 1, max_len, model.embd.embedding_dim, device=memory.device)
    inputs = [start_tok] + list(ids[:-1])
    for step, token in enumerate(inputs):
        _, cache = model.decoders(model.embd(torch.tensor([[token]], device=memory.device)), cache, memory, mask, step)
    feats = model.color_pred1(cache[0, -1].unsqueeze(0))
    return (model.color_pred_fg(feats)[0], model.color_pred_bg(feats)[0],
            model.color_pred_fg_ind(feats)[0], model.color_pred_bg_ind(feats)[0])


def better_reading(text, found, margin=OCR_CHOICE_MARGIN):
    """Index in `found` ([(text, ids, log-probability)...], likeliest first) of the reading to
    take instead of the engine's `text`, or None.  A reading wins with more words the list knows
    and no more it does not know (quality.ocr_words), among those at most `margin` below the
    likeliest; the most known words first, then the fewest unknown, then the likelier.  A reading
    that only drops words ("VELMORA ANNA" -> "ANNA") knows no more words and never wins, and
    numbers and the words A, I and O count neither way ("GK" -> "6K" and "BWAH-" -> "BWAH I"
    do not win).  A reading of fewer than OCR_CHOICE_MIN_CHARS letters and digits stays, and a
    line read all in capitals takes no reading with a small letter: there the small letter is the
    OCR mistaking a shape ("SOUI" -> "SOUl" or "soul" would lose the capitals).  A reading that
    changes a number, a broken piece of a word, a stutter, a stretched shout or an honorific of
    the engine's (quality.words_to_keep: "19" -> "1", "PA-" -> "PAT", "B-BUT" -> "BUT",
    "SENPAI" -> "SEN PAI") never wins: nothing tells that change right."""
    from collections import Counter
    from quality import ocr_words, words_to_keep

    def counts(reading):
        words = ocr_words(reading)
        return sum(ok is True for _, ok in words), sum(ok is False for _, ok in words)
    if sum(ch.isalnum() for ch in str(text)) < OCR_CHOICE_MIN_CHARS:
        return None
    known, unknown = counts(text)
    if not unknown or not found:
        return None
    capitals = not any(ch.islower() for ch in str(text))
    keep = Counter(words_to_keep(text))
    best, best_key = None, (known, -unknown)
    for k, (alt, _ids, score) in enumerate(found):
        if score < found[0][2] - margin:
            break
        if capitals and any(ch.islower() for ch in alt):
            continue
        if keep - Counter(word.upper() for word, _ in ocr_words(alt)):
            continue
        alt_known, alt_unknown = counts(alt)
        if alt_known > known and alt_unknown <= unknown and (alt_known, -alt_unknown) > best_key:
            best, best_key = k, (alt_known, -alt_unknown)
    return best


def choose_readings(original):
    """Wrap the 48px OCR's batch search (OCR.infer_beam_batch_tensor) with OCR_CHOICE_MARGIN.

    The confidence of the engine's own reading is kept, so the lines kept or dropped by it stay
    the same.  Only inside the page's first reading of its lines (rescue_ocr sets _OCR_CHOOSING).
    """
    def infer(self, img, img_widths, beams_k=5, start_tok=1, end_tok=2, pad_tok=0,
              max_finished_hypos=2, max_seq_length=384):
        result = list(original(self, img, img_widths, beams_k, start_tok, end_tok, pad_tok,
                               max_finished_hypos, max_seq_length))
        if not _OCR_CHOOSING.get():
            return result
        try:
            import torch
            from quality import unknown_words
            changed = 0
            with torch.no_grad():
                for i, (ids, prob, *_colours) in enumerate(result):
                    text = _token_text(self.dictionary, ids, end_tok)
                    if not unknown_words(text):
                        continue
                    memory, mask, found = ocr_alternatives(self, img[i:i + 1], img_widths[i], start_tok, end_tok,
                                                           max_len=max_seq_length)
                    pick = better_reading(text, found)
                    if pick is None:
                        continue
                    best = found[pick][1]
                    colours = _reading_colours(self, memory, mask, best, start_tok, max_seq_length)
                    result[i] = (torch.tensor(best, device=img.device), prob, *colours)
                    changed += 1
            if changed:
                print(f"OCR alternatives: {changed} line(s) read with fewer unknown words", flush=True)
        except Exception as exc:  # the engine's own readings stay
            print(f"OCR alternatives skipped: {type(exc).__name__}", flush=True)
        return result
    return infer


def rescue_ocr(original_ocr):
    """Read again, with a lower threshold, lines the OCR dropped inside a paragraph.

    The 48px OCR drops lines read with confidence below 0.2.  TBATE 236 p6: the
    bold italic "MUST'VE MAL-" had a box and was covered by the mask, but was
    dropped here and stayed in English between two translated lines.  The AI
    fixes small OCR mistakes, so a doubtful reading beats an untouched line.
    """
    async def ocr(self, config, ctx):
        before = list(ctx.textlines or [])
        ctx.mangalate_drawn = []
        try:
            white = await read_haloed(self, config, ctx, before)
        except Exception as exc:  # the page reading stays as it is
            print(f"Halo reading skipped: {type(exc).__name__}", flush=True)
            white = {}
        ctx.mangalate_turns, ctx.mangalate_shouts, ctx.mangalate_seeds = {}, set(), {}
        try:
            turned = await read_sideways(self, config, ctx, before)
        except Exception as exc:  # the engine's reading stays
            print(f"Sideways reading skipped: {type(exc).__name__}", flush=True)
            turned = {}
        choosing = _OCR_CHOOSING.set(True)
        try:
            result = await original_ocr(self, config, ctx)
        finally:
            _OCR_CHOOSING.reset(choosing)
        if white:
            # The surer reading of each haloed line; one the OCR dropped on the page is kept when
            # read on white as surely as the OCR keeps a line.
            kept = {id(line) for line in result}
            better = 0
            for line in before:
                read = white.get(id(line))
                bar = float(getattr(line, "prob", 0) or 0) if id(line) in kept else HALO_PROB
                if read is None or read.prob <= bar:
                    continue
                line.text, line.prob = read.text, read.prob
                if id(line) not in kept:  # its colours too: the page reading gave none
                    for name in ("fg_r", "fg_g", "fg_b", "bg_r", "bg_g", "bg_b"):
                        if hasattr(read, name):
                            setattr(line, name, getattr(read, name))
                    result = list(result) + [line]
                better += 1
            print(f"Halo reading: {better} of {len(white)} haloed lines read better on white", flush=True)
        if turned:
            # The surest of the engine's reading and the turned ones.  A block read turned replaces
            # its vertical lines with one line over the block; one the engine dropped is kept when
            # read turned as surely as the OCR keeps a line.
            import numpy as np
            from manga_translator.utils import Quadrilateral
            kept = {id(line) for line in result}
            ctx.mangalate_turns = {}
            for line in before:
                if id(line) not in turned:
                    continue
                text, prob, way, members, (x0, y0, x1, y1), colours = turned[id(line)]
                engine = [float(getattr(m, "prob", 0) or 0) for m in members if id(m) in kept]
                bar = max(engine) if engine else HALO_PROB
                if id(line) in (getattr(ctx, "mangalate_seeds", None) or {}):
                    bar = SEED_PROB  # one letter of a column read alone ("H" for "I") is no reading of it
                # A tie goes to the turned reading: down the page it is the engine's own, and the
                # way it was read is what letters the translation turned.
                if prob < bar - SIDEWAYS_TIE or not any(ch.isalpha() for ch in str(text)):
                    continue
                whole = Quadrilateral(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.int64),
                                      text, max(prob, bar))
                for name in ("fg_r", "fg_g", "fg_b", "bg_r", "bg_g", "bg_b"):
                    if hasattr(colours, name):
                        setattr(whole, name, getattr(colours, name))
                gone = {id(m) for m in members}
                result = [l for l in result if id(l) not in gone] + [whole]
                ctx.mangalate_turns[_box_key(whole.pts)] = way
                letters = (getattr(ctx, "mangalate_seeds", None) or {}).get(id(line))
                if letters is not None:
                    # A shout of which the detector marked one letter: all its letters are cleaned,
                    # and it is lettered as a shout (lettering.shout_font).
                    ctx.mangalate_shouts = getattr(ctx, "mangalate_shouts", set()) | {_box_key(whole.pts)}
                    raw = getattr(ctx, "mask_raw", None)
                    if raw is not None and np.asarray(raw).shape[:2] == letters.shape:
                        import cv2
                        grown = cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        ctx.mask_raw = np.where(grown, 255, np.asarray(raw)).astype(np.asarray(raw).dtype)
            print(f"Sideways reading: {len(ctx.mangalate_turns)} of {len(turned)} tall blocks read turned", flush=True)
        kept = {id(line) for line in result}
        # A letter read as part of a stacked column (stacked_seeds) is in that column now.
        seeded = set(getattr(ctx, "mangalate_seeds", None) or {}) if getattr(ctx, "mangalate_shouts", None) else set()
        lost = [line for line in before if id(line) not in kept and id(line) not in seeded
                and getattr(line, "direction", "h") == "h"]
        ctx.mangalate_arcs = {}
        try:
            arcs = await read_arcs(self, config, ctx, lost)
        except Exception as exc:  # the dropped lines stay dropped
            print(f"Arc reading skipped: {type(exc).__name__}", flush=True)
            arcs = []
        for line, text, prob, arc in arcs:
            line.text, line.prob = text, prob
            result = list(result) + [line]
            ctx.mangalate_turns[_box_key(line.pts)] = "arc"
            ctx.mangalate_arcs[_box_key(line.pts)] = arc
        if arcs:
            print(f"Arc reading: {len(arcs)} line(s) along a curve read", flush=True)
            kept = {id(line) for line in result}
            lost = [line for line in lost if id(line) not in kept]
        from quality import _box
        # --diagnostics only: what the OCR read on each line, and the lines it dropped.
        ctx.mangalate_ocr_lines = [{"caixa": list(_box(l.pts)), "texto": str(getattr(l, "text", "")),
                                    "prob": round(float(getattr(l, "prob", 0) or 0), 3)} for l in result]
        ctx.mangalate_ocr_lost = [list(_box(l.pts)) for l in lost]
        ctx.mangalate_unread = []
        if not lost:
            return result
        import numpy as np
        from quality import near_lines, trim_lost
        # Only lines with letters are a paragraph to rescue into: a lone "!!" is not.
        kept_boxes = [_box(l.pts) for l in result if getattr(l, "direction", "h") == "h"
                      and any(ch.isalnum() for ch in str(getattr(l, "text", "") or ""))]
        # A dropped box that also covers a kept line beside it is too tall to look like a line:
        # it is read again without those rows (One Piece 1161 p8, "HIM?!").
        trimmed = [trim_lost(_box(l.pts), kept_boxes) for l in lost]
        from manga_translator.ocr import dispatch as dispatch_ocr
        retry = config.ocr.model_copy(deep=True) if hasattr(config.ocr, "model_copy") else config.ocr
        retry.prob = RESCUE_PROB
        # A drawing the detector took for a line (an anger vein, One Piece 1161 p16) comes back
        # as one consonant repeated, "JJJJ": real speech has two different letters or a vowel.
        # A drawn-out vowel ("AAA!!!", the end of a cry split in two lines) is still speech.
        def letters(line):
            return [ch.upper() for ch in str(line.text) if ch.isalpha()]
        def drawing(line):
            found = set(letters(line))
            return len(found) == 1 and not found & set("AEIOUY")
        from quality_words import ALONE_WIDE, english_line
        rescued, ctx.mangalate_drawn, tried, lone = [], [], set(), set()

        async def chain():
            # A line beside a line read again is read again too: in a narrow condensed font the last
            # two lines of a caption were dropped, and the last one stayed in English (webtoon "WORLD.").
            # A line beside only lines kept as English text (lone, below) is held to that too: the
            # handle over a post ("@AAAXX" read "GAAA") stays out, and unread, its block stays as
            # drawn instead of half translated.
            nonlocal rescued
            while True:
                beside = kept_boxes + [_box(l.pts) for l in rescued]
                loose = set(near_lines(trimmed, kept_boxes + [_box(l.pts) for l in rescued if id(l) not in lone]))
                candidates, strict = [], set()
                for i in near_lines(trimmed, beside):
                    if i in tried:
                        continue
                    tried.add(i)
                    line = lost[i]
                    if trimmed[i] != _box(line.pts):
                        from manga_translator.utils import Quadrilateral
                        x0, y0, x1, y1 = trimmed[i]
                        line = Quadrilateral(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.int64), "",
                                             getattr(line, "prob", 0.0))
                    candidates.append(line)
                    if i not in loose:
                        strict.add(id(line))
                if not candidates:
                    break
                # Read again, a dropped line is still the line's first reading: it chooses like one
                # (choose_readings), or whether a doubtful line is fixed hangs on the batch it was read in.
                choosing = _OCR_CHOOSING.set(True)
                try:
                    read = await dispatch_ocr(config.ocr.ocr, ctx.img_rgb, candidates, retry, self.device, self.verbose)
                finally:
                    _OCR_CHOOSING.reset(choosing)
                new = [line for line in read if len(letters(line)) >= 2 and not drawing(line)
                       and (id(line) not in strict or english_line(line.text))]
                lone.update(id(line) for line in new if id(line) in strict)
                rescued += new
                # Kept out of the cleaning mask by refine_mask_consistently.
                ctx.mangalate_drawn += [list(_box(l.pts)) for l in read if len(letters(l)) >= 2 and drawing(l)]

        await chain()
        # Then a dropped line the chain from the kept lines did not reach is read again too, and kept
        # only when it reads as English text (quality_words.english_line): a translator's note in
        # lower-case italics, read at 0.1 under the OCR's bar, was lost whole, while a drawing the
        # detector took for a line does not read as words.  Only a box wide enough to hold words is
        # read: a lone mark, letter or kana costs a reading.  The lines beside it follow, held to it.
        alone = [i for i in range(len(lost)) if i not in tried and getattr(lost[i], "direction", "h") == "h"
                 and trimmed[i][2] - trimmed[i][0] >= ALONE_WIDE * max(1, trimmed[i][3] - trimmed[i][1])]
        if alone:
            choosing = _OCR_CHOOSING.set(True)
            try:
                read = await dispatch_ocr(config.ocr.ocr, ctx.img_rgb, [lost[i] for i in alone], retry,
                                          self.device, self.verbose)
            finally:
                _OCR_CHOOSING.reset(choosing)
            found = {id(line) for line in read if english_line(line.text)}
            for i in alone:
                if id(lost[i]) in found:
                    tried.add(i)
                    rescued.append(lost[i])
                    lone.add(id(lost[i]))
            if found:
                print(f"OCR rescue: {len(found)} dropped line(s) read again as English text", flush=True)
                await chain()
        if not tried:
            return result
        # Lines beside the text that stay unread: their block is left as drawn (classify_regions).
        read_again = {_box(l.pts) for l in rescued}
        drawn = {tuple(b) for b in ctx.mangalate_drawn}
        ctx.mangalate_unread = [trimmed[i] for i in sorted(tried)
                                if trimmed[i] not in read_again and trimmed[i] not in drawn]
        render = getattr(config, "render", None)
        for line in rescued:
            if getattr(render, "font_color_fg", None):
                line.fg_r, line.fg_g, line.fg_b = render.font_color_fg
            if getattr(render, "font_color_bg", None):
                line.bg_r, line.bg_g, line.bg_b = render.font_color_bg
        ctx.mangalate_ocr_rescued = [{"caixa": list(_box(l.pts)), "prob": round(float(l.prob), 3)} for l in rescued]
        if rescued:
            print(f"OCR rescue: {len(rescued)} of {len(lost)} dropped lines read again", flush=True)
        return list(result) + rescued
    return ocr


async def refine_mask_consistently(self, config, ctx):
    """Mask every kept region; the art decision was already taken in classify_regions.

    The engine would otherwise re-run its colour test here and silently drop
    the mask of blocks that are still translated and rendered.
    """
    import cv2
    import numpy as np
    from manga_translator.mask_refinement import dispatch
    from quality import glyphs_to_clean
    mask = await dispatch(ctx.text_regions, ctx.img_rgb, ctx.mask_raw, "fit_text",
                          config.mask_dilation_offset, 0, self.verbose, self.kernel_size)
    # Pieces of letters the detector mask missed (italic overhangs, the last dots of
    # "...") would stay on the page as stray marks: add the letters of the text inside
    # the bubble interior (quality.glyphs_to_clean).
    h, w = mask.shape[:2]
    grown = np.zeros((h, w), bool)
    for region in ctx.text_regions or []:
        grown |= glyphs_to_clean(ctx.img_rgb, region.xyxy, _line_size(region))
    if grown.any():
        mask = mask.copy()
        mask[grown] = 255
    # A drawing the OCR read as "JJJJ" (quality.drawn_marks) stays whole.
    drawn = getattr(ctx, "mangalate_drawn", None)
    if drawn:
        try:
            from quality import drawn_marks
            keep = drawn_marks(ctx.img_rgb, drawn)
            if keep.any():
                mask = mask.copy()
                mask[keep] = 0
        except Exception as exc:  # never lose a page over this
            print(f"Drawn marks skipped: {type(exc).__name__}", flush=True)
    # In a bubble, a symbol at the end of a line (an anger vein) and the large strokes of a
    # drawing the mask reached (a face over a label, the outline) stay as drawn.
    try:
        from quality import drawing_around, line_symbols
        kept = 0
        for region in ctx.text_regions or []:
            if (getattr(region, "mangalate_background", None) or {}).get("kind") != "interior":
                continue
            text = [q for other in ctx.text_regions if other is not region for q in np.asarray(other.lines)]
            keep = line_symbols(ctx.img_rgb, region.lines) | drawing_around(ctx.img_rgb, region.lines, _line_size(region), text)
            hit = keep & (mask > 0)
            if hit.any():
                mask = mask.copy()
                mask[hit] = 0
                kept += 1
        if kept:
            print(f"Drawing kept: {kept} region(s)", flush=True)
    except Exception as exc:  # never lose a page over this
        print(f"Drawing kept skipped: {type(exc).__name__}", flush=True)
    # The lines of a block kept as drawn (art, a logo, a sound effect, the small print of a form)
    # are never cleaned by the mask of a translated block whose box runs onto them.
    preserved = getattr(ctx, "mangalate_preserved", None)
    if preserved:
        try:
            from quality import kept_lines
            keep = kept_lines(mask.shape, preserved, ctx.text_regions, cv2.cvtColor(np.asarray(ctx.img_rgb), cv2.COLOR_RGB2GRAY))
            if keep.any():
                mask = mask.copy()
                mask[keep] = 0
        except Exception as exc:  # never lose a page over this
            print(f"Kept lines skipped: {type(exc).__name__}", flush=True)
    # A system window: the cleaning stays inside its frame (the frame and the drawing around stay),
    # and the cleaning of a bubble next to it too.
    from quality import other_boxes
    for region in ctx.text_regions or []:
        window = getattr(region, "mangalate_window", None)
        if (getattr(region, "mangalate_background", None) or {}).get("kind") != "janela" or not window:
            continue
        try:
            rx0, ry0, rx1, ry1 = window["rect"]
            pad = int(max(8, region.font_size))
            x0, y0, x1, y1 = max(0, rx0 - pad), max(0, ry0 - pad), min(w, rx1 + 1 + pad), min(h, ry1 + 1 + pad)
            allowed = np.zeros((h, w), bool)
            if window.get("poly") is not None:  # a tilted window: the inside of its turned frame
                poly = np.round(np.asarray(window["poly"], np.float32)).astype(np.int32)
                x0, y0 = max(0, int(poly[:, 0].min()) - pad), max(0, int(poly[:, 1].min()) - pad)
                x1, y1 = min(w, int(poly[:, 0].max()) + 1 + pad), min(h, int(poly[:, 1].max()) + 1 + pad)
                inside = np.zeros((h, w), np.uint8)
                cv2.fillPoly(inside, [poly.reshape(-1, 1, 2)], 1)
                allowed |= inside > 0
            else:
                allowed[max(0, ry0):max(0, ry1 + 1), max(0, rx0):max(0, rx1 + 1)] = True
            allowed |= other_boxes(ctx.img_rgb, ctx.text_regions, region)
            mask = mask.copy()
            mask[y0:y1, x0:x1][~allowed[y0:y1, x0:x1]] = 0
        except Exception as exc:  # never lose a page over this
            print(f"Window mask skipped: {type(exc).__name__}", flush=True)
            continue
        try:  # the glow of its letters past the mask goes with them (quality.window_glow)
            from quality import window_glow
            mask[window_glow(ctx.img_rgb, mask, window, region.lines)] = 255
        except Exception as exc:  # cleaned as the mask says
            print(f"Window glow skipped: {type(exc).__name__}", flush=True)
    # Light letters on the dark ground of a bubble: their glow past the mask goes with them
    # (quality.bubble_glow), the paper and the outline of the bubble stay.
    for region in ctx.text_regions or []:
        light = getattr(region, "mangalate_light", None)
        if (getattr(region, "mangalate_background", None) or {}).get("kind") != "interior" or not light:
            continue
        try:
            from quality import bubble_glow
            extra = bubble_glow(ctx.img_rgb, mask, region.lines, light["ground"], light["letters"])
            if extra.any():
                mask = mask.copy()
                mask[extra] = 255
        except Exception as exc:  # cleaned as the mask says
            print(f"Bubble glow skipped: {type(exc).__name__}", flush=True)
    # Outlined lettering over the art, or lettering crossed by strokes of the drawing: the
    # cleaning stays on the letters (and their outline).
    from quality import letters_area, other_boxes, outlined_area, outlined_on_lines
    for region in ctx.text_regions or []:
        kind = (getattr(region, "mangalate_background", None) or {}).get("kind")
        if kind not in ("contorno", "tracos"):
            continue
        x0, y0, x1, y1 = (int(v) for v in region.xyxy)
        pad = int(max(8, region.font_size))
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        own = None
        if kind == "contorno":
            allowed = outlined_area(ctx.img_rgb, region.lines)
            own = outlined_on_lines(ctx.img_rgb, region.lines)
        else:
            try:
                raw = ctx.mask_raw
                if raw.shape[:2] != (h, w):
                    raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
                allowed = letters_area(ctx.img_rgb, raw, region.lines)
            except Exception as exc:  # cleaned like a bubble, as before: never lose the speech
                print(f"Letters-only cleaning skipped: {type(exc).__name__}", flush=True)
                continue
        allowed = allowed | other_boxes(ctx.img_rgb, ctx.text_regions, region)  # the cleaning of a bubble next to it stays
        mask = mask.copy()
        mask[y0:y1, x0:x1][~allowed[y0:y1, x0:x1]] = 0
        if own is not None:  # letters the detector reached only in part (Grand Blue 106 p27 "...THEY") are cleaned whole
            for kept in preserved or []:
                kx0, ky0, kx1, ky1 = (int(v) for v in kept.xyxy)
                own[max(0, ky0):ky1, max(0, kx0):kx1] = False
            mask[y0:y1, x0:x1][own[y0:y1, x0:x1]] = 255
    return mask


def validate_page_translations(original_translate):
    async def translate(self, config, ctx):
        regions = list(ctx.text_regions or [])
        result = await original_translate(self, config, ctx)
        if not legacy_quality() and isinstance(result, list):
            import re
            import unicodedata
            from quality import (normalize_spacing, rejoin_numbers, page_names, same_text, sentence_case, source_names, square_brackets,
                                 tidy_start, unchanged_english)
            texts = [getattr(region, "translation", None) for region in result]
            names = page_names([t for t in texts if isinstance(t, str)])
            names |= {g["target"] for g in (page_context() or {}).get("glossary", [])}
            # The engine drops an answer equal to its source, and the English lettering stays
            # (op1161 p16 "AH.."). What reads the same in Portuguese is lettered like the rest;
            # an English echo stays as drawn and is reported with the preserved regions.
            kept = {id(region) for region in result}
            same = [region for region in regions if id(region) not in kept
                    and isinstance(getattr(region, "translation", None), str)
                    and same_text(region.text, region.translation) and re.search(r"[^\W\d_]", region.text)]
            back = {id(region) for region in same if not unchanged_english(region.text, names)}
            for region in same:
                if id(region) in back:
                    region.mangalate_same_as_source = True  # memory.remember learns no name from it
            if same:
                if kept <= {id(region) for region in regions}:  # same order as before: the early cleaning stays
                    result = [region for region in regions if id(region) in kept or id(region) in back]
                else:
                    result = result + [region for region in same if id(region) in back]
                for region in same:
                    if id(region) not in back:
                        region.mangalate_background = dict(getattr(region, "mangalate_background", None) or {},
                                                           devolvida_igual=True)
                        ctx.mangalate_preserved = list(getattr(ctx, "mangalate_preserved", None) or []) + [region]
                print(f"Same as the original: {len(back)} lettered, {len(same) - len(back)} left as drawn", flush=True)
            # No letter or digit and a drawing symbol: a mark of the art the OCR read (manhwa antigo p7,
            # the dots of a drawn "!!!!" read "‥ ●" came back "..." and the cleaning cut into the "!").
            drawn = [region for region in result if not re.search(r"[^\W_]", str(getattr(region, "text", "")))
                     and any(unicodedata.category(c).startswith("S") for c in str(getattr(region, "text", "")))]
            if drawn:
                result = [region for region in result if all(region is not mark for mark in drawn)]
                ctx.mangalate_preserved = list(getattr(ctx, "mangalate_preserved", None) or []) + drawn
                print(f"Drawn marks left as drawn: {len(drawn)}", flush=True)
            # A tag in place of the line ("【SFX】") still there after the second try: the line stays
            # as drawn and the page goes to review, never the tag lettered in the bubble.
            from quality_translation import PLACEHOLDER
            tagged = [region for region in result if PLACEHOLDER.match(str(getattr(region, "translation", "")))
                      and not PLACEHOLDER.match(str(getattr(region, "text", "")))]
            if tagged:
                result = [region for region in result if all(region is not tag for tag in tagged)]
                ctx.mangalate_preserved = list(getattr(ctx, "mangalate_preserved", None) or []) + tagged
                print(f"Tag in place of the line, left as drawn: {len(tagged)}", flush=True)
            for region in result:
                if isinstance(getattr(region, "translation", None), str):
                    # The (m)/(f) marks belong to the terms line only (memory.TERMS_INSTRUCTION);
                    # Grand Blue p42 got "Bob (m)" written on the page.
                    region.translation = re.sub(r"\s*\((?:m|f)\)(?!\w)", "", region.translation)
                    # Model control tokens that leaked into the answer (Grand Blue p22: "Kouhei: 5 pts. <|10|").
                    region.translation = re.sub(r"\s*<\|[^<>|]{0,20}(?:\|>?|>|$)", "", region.translation)
                    own = names | source_names(getattr(region, "text", ""), region.translation)
                    fixed = sentence_case(region.translation, own)
                    fixed = tidy_start(fixed, getattr(region, "text", ""), own)
                    window = (getattr(region, "mangalate_background", None) or {}).get("kind") == "janela"
                    fixed = square_brackets(fixed, getattr(region, "text", ""), window=window)
                    region.translation = rejoin_numbers(normalize_spacing(fixed), getattr(region, "text", ""))
            try:  # brackets the OCR missed on one window of the page (quality.page_window_brackets)
                from quality import page_window_brackets
                wins = [(getattr(r, "mangalate_background", None) or {}).get("kind") == "janela" for r in result]
                for region, text in zip(result, page_window_brackets([getattr(r, "translation", None) for r in result],
                                                                      [getattr(r, "text", "") for r in result], wins)):
                    region.translation = text
            except Exception as exc:  # the translations stay as they are
                print(f"Window brackets skipped: {type(exc).__name__}", flush=True)
        blank = sum(not getattr(region, "translation", "").strip() for region in regions)
        unchanged = sum(getattr(region, "translation", "").strip().lower() == region.text.strip().lower()
                        for region in regions)
        print(f"Page translation: input_regions={len(regions)} output_regions={len(result)} blank={blank} unchanged={unchanged}",
              flush=True)
        if regions and not result and blank:
            raise ValueError("Page contains recognized text but no usable translations")
        return result
    return translate


class PanelCV:
    """Normalize OpenCV 4/5 geometry only inside the legacy panel finder."""
    def __init__(self, cv):
        self.cv = cv

    def __getattr__(self, name):
        return getattr(self.cv, name)

    def findContours(self, *args, **kwargs):
        import numpy as np
        parts = list(self.cv.findContours(*args, **kwargs))
        parts[-2] = [np.asarray(contour).reshape(-1, 1, 2) for contour in parts[-2]]
        return tuple(parts)

    def approxPolyDP(self, *args, **kwargs):
        return self.cv.approxPolyDP(*args, **kwargs).reshape(-1, 1, 2)

    def convexHull(self, *args, **kwargs):
        return self.cv.convexHull(*args, **kwargs).reshape(-1, 1, 2)

    def createLineSegmentDetector(self, *args, **kwargs):
        from types import SimpleNamespace
        detector = self.cv.createLineSegmentDetector(*args, **kwargs)
        def detect(*detect_args, **detect_kwargs):
            parts = list(detector.detect(*detect_args, **detect_kwargs))
            if parts[0] is not None:
                parts[0] = parts[0].reshape(-1, 1, 4)
            return tuple(parts)
        return SimpleNamespace(detect=detect)


def find_panels(img_rgb, rtl=True):
    import cv2
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from manga_translator.utils.panel.kumikolib import Kumiko
    # Always remove the intermediate page, even if the panel finder fails.
    with TemporaryDirectory(prefix="mangalate-panel-") as folder:
        path = str(Path(folder) / "page.png")
        if not cv2.imwrite(path, img_rgb):
            raise ValueError("Panel image could not be written")
        finder = Kumiko({"rtl": rtl})
        finder.parse_image(path)
        infos = finder.get_infos()
        return infos[0]["panels"] if infos else []


def apply_compatibility():
    from manga_translator import MangaTranslator
    from manga_translator.translators.nllb import NLLBTranslator, ISO_639_1_TO_FLORES_200
    from manga_translator.translators.custom_openai import CustomOpenAiTranslator
    ISO_639_1_TO_FLORES_200.pop("kn", None)  # Kannada is not Korean.
    ISO_639_1_TO_FLORES_200["ko"] = "kor_Hang"
    NLLBTranslator._translate_batch = translate_nllb_batch
    NLLBTranslator._load = load_nllb
    NLLBTranslator._infer = infer_nllb
    NLLBTranslator._LANGUAGE_CODE_MAP["POL"] = "pol_Latn"
    import cv2
    import importlib
    cv = PanelCV(cv2)
    for name in ("page", "panel", "debug"):
        module = importlib.import_module("manga_translator.utils.panel.lib." + name)
        module.cv = cv
    from manga_translator.utils import panel, sort
    panel.get_panels_from_array = find_panels
    sort.get_panels_from_array = find_panels
    if not getattr(CustomOpenAiTranslator, "_mangalate_compat_applied", False):
        CustomOpenAiTranslator._request_translation = request_byok_translation
        CustomOpenAiTranslator._translate = validate_byok_results(translate_byok)
        CustomOpenAiTranslator._mangalate_compat_applied = True
    if not getattr(MangaTranslator, "_mangalate_compat_applied", False):
        MangaTranslator._run_text_translation = validate_page_translations(MangaTranslator._run_text_translation)
        if not legacy_quality():
            MangaTranslator._run_textline_merge = classify_regions(MangaTranslator._run_textline_merge)
            MangaTranslator._run_mask_refinement = refine_mask_consistently
            MangaTranslator._run_ocr = rescue_ocr(MangaTranslator._run_ocr)
            try:
                from manga_translator.ocr.model_48px import OCR as Ocr48
                Ocr48.infer_beam_batch_tensor = choose_readings(Ocr48.infer_beam_batch_tensor)
            except Exception as error:  # the engine's own readings; the hooks below still go in
                print(f"OCR alternatives off: {type(error).__name__}", flush=True)
            MangaTranslator._run_text_rendering = keep_clean_copy(MangaTranslator._run_text_rendering)
            MangaTranslator._run_detection = repair_textlines(detection_fallback(MangaTranslator._run_detection))
            from manga_translator.rendering import text_render
            from quality import compact_symbols, whole_word_breaker
            text_render.compact_special_symbols = compact_symbols(text_render.compact_special_symbols)
            text_render.calc_horizontal = whole_word_breaker(text_render.calc_horizontal,
                                                             text_render.get_string_width)
            if os.environ.get("MANGALATE_BUBBLE_LAYOUT", "true").lower() != "false":
                import manga_translator.rendering as rendering
                bubble_layout(rendering, text_render)
        from speed import install
        install(MangaTranslator)
        MangaTranslator._mangalate_compat_applied = True
