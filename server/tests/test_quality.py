"""Regression tests for cleanup classification and Portuguese line breaking.

Only numpy/OpenCV are needed; all images are synthetic.
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quality
from quality import (broken_words, bubble_glyphs, glyphs_to_clean, classify_region, compact_symbols, normalize_spacing,
                     repair_lines, whole_word_breaker)

RNG = np.random.default_rng(65)


def page(fill=(255, 255, 255), size=(400, 300)):
    return np.full((size[1], size[0], 3), fill, np.uint8)


def write(image, text, origin, colour, scale=0.9):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)
    return image


def text_mask(image, background):
    diff = np.abs(image.astype(int) - np.asarray(background, int)).sum(axis=2)
    return (diff > 90).astype(np.uint8) * 255


def bubble(image, centre, axes, fill, outline=(0, 0, 0)):
    cv2.ellipse(image, centre, axes, 0, 0, 360, fill, -1, cv2.LINE_AA)
    cv2.ellipse(image, centre, axes, 0, 0, 360, outline, 3, cv2.LINE_AA)
    return image


def quad(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def noisy_art(size=(400, 300)):
    art = RNG.integers(0, 255, (size[1] // 10, size[0] // 10, 3), dtype=np.uint8)
    return cv2.resize(art, size, interpolation=cv2.INTER_NEAREST)


class BackgroundTest(unittest.TestCase):
    def check(self, image, background, box, expected):
        mask = text_mask(image, background)
        verdict = classify_region(image, mask, [quad(*box)])
        self.assertEqual(verdict["kind"], expected, verdict)
        return verdict

    def outlined(self, outline=True, colour=(255, 255, 255)):
        image = noisy_art((420, 200))
        letters = np.zeros(image.shape[:2], np.uint8)
        for text, y in (("SO THIS", 80), ("IS IT?", 140)):
            cv2.putText(letters, text, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 4)
        if outline:
            image[cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0] = (0, 0, 0)
        image[letters > 0] = colour
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[40:155, 50:330] = 255
        return image, mask, [quad(55, 45, 320, 90), quad(55, 105, 270, 150)]

    def test_outlined_lettering_over_art_is_its_own_interior(self):
        # Grand Blue 102 p31: white letters with a thick black outline over a dark,
        # toned background.  The outline belongs to the lettering, not to the art.
        image, mask, quads = self.outlined()
        self.assertEqual(classify_region(image, mask, quads)["kind"], "contorno")

    def test_one_outlined_word_over_art_stays_art(self):
        # The usual sound effect: one word, white with a black outline, drawn over the art.
        image = noisy_art((420, 200))
        letters = np.zeros(image.shape[:2], np.uint8)
        cv2.putText(letters, "BAM", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 4)
        image[cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0] = (0, 0, 0)
        image[letters > 0] = (255, 255, 255)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[60:125, 50:200] = 255
        self.assertEqual(classify_region(image, mask, [quad(55, 65, 190, 120)])["kind"], "art")

    def haloed_on_black(self, tone=(150, 140)):
        """Dark letters with a white halo and a black outline over dark, toned art (the same
        lettering as above, seen the other way round); a light screentone from ``tone`` (x, y)
        down to the right, under the end of the last word."""
        image = noisy_art((420, 200)) // 3
        letters = np.zeros(image.shape[:2], np.uint8)
        for text, y in (("SO THIS", 80), ("IS IT?", 140)):
            cv2.putText(letters, text, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 6)
        image[cv2.dilate(letters, np.ones((13, 13), np.uint8)) > 0] = 0
        x, y = tone
        image[y:, x:] = 255
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):  # dark dots on white
            image[y + dy::4, x + dx::4] = 0
        image[cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0] = 255
        image[letters > 0] = 0
        return image, letters, [quad(55, 45, 320, 90), quad(55, 105, 270, 150)]

    def test_haloed_words_touching_a_light_tone_are_cleaned_whole(self):
        # Grand Blue 106 p27: the halo of the words next to the hair's light screentone runs
        # into it; only the letters whose halo stayed closed were cleaned, and "THEY", "LIKE",
        # "OTHER'S" and "CROTCH." stayed in English under the translation.
        image, letters, quads = self.haloed_on_black()
        self.assertEqual(classify_region(image, letters, quads)["kind"], "contorno")
        area = quality.outlined_area(image, quads)
        last = letters.copy()
        last[:100, :] = 0
        last[:, :130] = 0
        self.assertGreater(last.sum(), 0)
        self.assertGreater(np.mean(area[last > 0]), 0.98)
        self.assertGreater(np.mean(area[letters > 0]), 0.98)
        # The tone past the halo stays as drawn.
        near = cv2.dilate(letters, np.ones((31, 31), np.uint8)) > 0
        self.assertFalse(area[140:, 150:][~near[140:, 150:]].any())

    def test_the_inside_of_an_outlined_letter_with_a_soft_edge_is_cleaned_too(self):
        # Grand Blue 106 p27: the white of the "O" of "FOR" met its dark middle in a soft grey
        # edge, so it did not count as a letter; the letters around it were cleaned and the white
        # of the "O" stayed as a blot in the middle of the translation.
        image = noisy_art((420, 200)) // 3
        letters = np.zeros(image.shape[:2], np.uint8)
        for text, y in (("SO THIS", 80), ("IS IT?", 140)):
            cv2.putText(letters, text, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 4)
        cv2.ellipse(letters, (285, 124), (14, 17), 0, 0, 360, 255, 5)
        image[cv2.dilate(letters, np.ones((13, 13), np.uint8)) > 0] = 255  # the white halo around the words
        image[cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0] = 0
        image[letters > 0] = 255
        cv2.ellipse(image, (285, 124), (11, 14), 0, 0, 360, (150, 150, 150), 2)
        quads = [quad(55, 45, 320, 90), quad(55, 100, 305, 150)]
        self.assertEqual(classify_region(image, letters, quads)["kind"], "contorno")
        inside = np.zeros_like(letters)
        cv2.ellipse(inside, (285, 124), (17, 20), 0, 0, 360, 255, -1)
        area = quality.outlined_area(image, quads)
        self.assertGreater(np.mean(area[inside > 0]), 0.98)
        # The art between the two lines stays as drawn.
        self.assertLess(np.mean(area[92:98, 60:300]), 0.5)

    @staticmethod
    def refine_mask(image, raw, regions):
        """refine_mask_consistently with the engine's own refinement left out (it returns the raw mask)."""
        import asyncio
        import types
        from types import SimpleNamespace
        from engine_compat import refine_mask_consistently
        fake = types.ModuleType("manga_translator.mask_refinement")
        async def dispatch(regions, img, mask, method, dilation, ignore, verbose, kernel):
            return mask.copy()
        fake.dispatch = dispatch
        package = types.ModuleType("manga_translator")
        package.mask_refinement = fake
        saved = {k: sys.modules.get(k) for k in ("manga_translator", "manga_translator.mask_refinement")}
        sys.modules.update({"manga_translator": package, "manga_translator.mask_refinement": fake})
        try:
            ctx = SimpleNamespace(img_rgb=image, mask_raw=raw, text_regions=regions)
            return asyncio.run(refine_mask_consistently(SimpleNamespace(verbose=False, kernel_size=3),
                                                        SimpleNamespace(mask_dilation_offset=0), ctx)) > 0
        finally:
            for key, value in saved.items():
                if value is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = value

    def test_letter_of_a_bubble_running_past_its_box_stays_cleaned_beside_lettering_over_strokes(self):
        # Grand Blue 102 p33: the "T" of "THERE'S" ran 4 px left of its box, into the margin of the
        # speech beside it, whose cleaning stays on its own letters; that edge was left out and
        # the cleaner drew a grey ghost of it.  A stroke of the drawing a little further stays, and
        # so does the outline of a bubble just past its box (manga p15, "LET'S DO IT!").
        from types import SimpleNamespace
        image = np.full((140, 280, 3), 255, np.uint8)
        raw = np.zeros(image.shape[:2], np.uint8)
        for x in range(24, 116, 14):  # the letters of the speech over the strokes
            image[52:70, x:x + 8] = 0
        image[52:70, 131:160] = 0  # a letter of the bubble beside it, starting 4 px before its box
        image[80:90, 121:125] = 0  # a stroke of the drawing, past the reach of the other box
        image[72:136, 130:132] = 0  # the outline of the bubble, 3 px from its box, under the letter
        raw[image[:, :, 0] == 0] = 255
        strokes = SimpleNamespace(xyxy=(20, 50, 120, 72), lines=[quad(20, 50, 120, 72)], font_size=20,
                                  mangalate_background={"kind": "tracos"})
        bubble = SimpleNamespace(xyxy=(135, 50, 250, 72), lines=[quad(135, 50, 250, 72)], font_size=20,
                                 mangalate_background={"kind": "interior"})
        mask = self.refine_mask(image, raw, [strokes, bubble])
        self.assertTrue(mask[52:70, 131:135].all())
        self.assertFalse(mask[80:90, 121:125].any())
        self.assertFalse(mask[72:92, 130:132].any())

    def test_drawing_beside_a_vertical_column_of_text_is_no_letter_of_it(self):
        # Letters of a column are as big as the column is wide, not as long: a blot of the drawing
        # touching its box was taken as a letter running past it, and its cleaning ran 60 px out.
        from types import SimpleNamespace
        image = np.full((400, 200, 3), 255, np.uint8)
        image[60:160, 56:140] = 0  # a blot of the drawing running into the column's box
        column = SimpleNamespace(xyxy=(40, 50, 60, 350), lines=[quad(40, 50, 60, 350)])
        boxes = quality.other_boxes(image, [column, None], None)
        self.assertFalse(boxes[60:160, 62:140].any())
        self.assertTrue(boxes[50:350, 40:60].all())

    def test_outlined_letters_the_detector_mask_reached_only_in_part_are_cleaned_whole(self):
        # Grand Blue 106 p27: the detector marked only the bottom half of "...THEY"; the outline
        # only limited the cleaning, and the top of the word stayed in English over the translation.
        from types import SimpleNamespace
        image, letters, quads = self.haloed_on_black()
        image = np.dstack([image] * 3) if image.ndim == 2 else image
        # A highlight of the drawing ringed in black, just past the end of the first line.
        cv2.circle(image, (340, 62), 9, (0, 0, 0), -1)
        cv2.circle(image, (340, 62), 5, (255, 255, 255), -1)
        raw = np.zeros(letters.shape, np.uint8)
        raw[68:90, 55:320] = 255  # the first line, from the middle of its letters down
        raw[105:150, 55:270] = 255
        region = SimpleNamespace(xyxy=(55, 45, 320, 150), lines=quads, font_size=40,
                                 mangalate_background={"kind": "contorno"})
        mask = self.refine_mask(image, raw, [region])
        top = letters.copy()
        top[95:, :] = 0
        self.assertGreater(np.mean(mask[top > 0]), 0.98)
        self.assertGreater(np.mean(mask[letters > 0]), 0.98)
        # The art past the outline stays as drawn.
        near = cv2.dilate(letters, np.ones((41, 41), np.uint8)) > 0
        self.assertFalse(mask[~near].any())
        self.assertFalse(mask[55:70, 333:348].any())

    def test_haloed_words_with_a_line_box_reaching_the_tone_stay_outlined_lettering(self):
        # Grand Blue 106 p27: the box of "LOOK LIKE", grown over its "KE", reached the light
        # tone beside the speech; only 57% of the light on the lines was closed halo, and the
        # speech stayed in English as art.  The halo that runs into the tone counts too.
        image, letters, quads = self.haloed_on_black(tone=(150, 120))
        quads[1] = quad(55, 105, 290, 150)
        self.assertEqual(classify_region(image, letters, quads)["kind"], "contorno")
        self.assertGreater(np.mean(quality.outlined_area(image, quads)[letters > 0]), 0.98)

    def test_dark_letters_in_a_white_bubble_are_not_outlined_lettering(self):
        image = noisy_art((420, 200))
        image[30:165, 45:335] = 255  # a narrow white bubble; the art comes right up to it
        letters = np.zeros(image.shape[:2], np.uint8)
        for text, y in (("SO THIS", 80), ("IS IT?", 140)):
            cv2.putText(letters, text, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 6)
        image[letters > 0] = 0
        self.assertNotEqual(classify_region(image, letters, [quad(55, 45, 320, 90), quad(55, 105, 270, 150)])["kind"],
                            "contorno")

    def test_plain_lettering_over_art_stays_art(self):
        for outline, colour in ((False, (255, 255, 255)), (False, (0, 0, 0))):
            image, mask, quads = self.outlined(outline, colour)
            self.assertEqual(classify_region(image, mask, quads)["kind"], "art", (outline, colour))

    def test_white_bubble_black_text_is_cleaned(self):
        image = bubble(page((90, 140, 200)), (200, 150), (150, 80), (255, 255, 255))
        write(image, "WHAT IS GOING ON?", (90, 160), (0, 0, 0), 0.75)
        self.check(image, (255, 255, 255), (88, 138, 320, 166), "interior")

    def test_coloured_text_in_tinted_bubble_is_cleaned(self):
        # 0.5.2 dropped this mask because the block had >10 coloured pixels.
        image = bubble(page(), (200, 150), (150, 80), (238, 226, 205), (150, 100, 40))
        write(image, "AT TOMORROW'S", (100, 145), (150, 90, 40))
        write(image, "BALL.", (165, 180), (150, 90, 40))
        self.check(image, (238, 226, 205), (98, 122, 305, 186), "interior")

    def test_red_text_on_white_burst_is_cleaned(self):
        image = page((250, 200, 210))
        pts = np.array([[60, 60], [200, 30], [340, 60], [370, 150], [340, 240], [200, 270], [60, 240], [30, 150]])
        cv2.fillPoly(image, [pts], (255, 255, 255))
        cv2.polylines(image, [pts], True, (220, 60, 90), 3)
        write(image, "NO WAY!", (130, 130), (220, 60, 90))
        write(image, "ABSOLUTELY NOT!", (85, 170), (220, 60, 90))
        self.check(image, (255, 255, 255), (83, 107, 320, 178), "interior")

    def test_gradient_bubble_is_cleaned(self):
        image = page()
        ramp = np.linspace(200, 250, 400).astype(np.uint8)
        image[:] = np.stack([ramp, np.full(400, 235, np.uint8), 255 - ramp // 4], axis=1)[None]
        write(image, "YES, I THINK WE", (90, 140), (30, 110, 60))
        write(image, "SHOULD DESTROY IT.", (75, 175), (30, 110, 60))
        mask = text_mask(image, image[5, 5]) * 0
        mask[115:185, 70:340] = (np.abs(image[115:185, 70:340].astype(int) - [30, 110, 60]).sum(axis=2) < 120) * 255
        verdict = classify_region(image, mask, [quad(73, 117, 335, 183)])
        self.assertEqual(verdict["kind"], "interior", verdict)

    def test_white_bubble_beside_coloured_art_is_cleaned(self):
        # 0.5.2 tested a wide rectangle that reached the art around the bubble.
        image = noisy_art()
        bubble(image, (200, 150), (140, 70), (255, 255, 255))
        write(image, "ABOUT DESTROYING", (95, 145), (20, 20, 60), 0.75)
        write(image, "THE MAGE TOWER", (105, 175), (20, 20, 60), 0.75)
        self.check(image, (255, 255, 255), (93, 125, 310, 182), "interior")

    def test_text_over_artwork_is_preserved(self):
        image = noisy_art()
        write(image, "CLENCH", (110, 160), (90, 20, 90), 1.4)
        mask = np.zeros(image.shape[:2], np.uint8)
        verdict = classify_region(image, mask, [quad(105, 120, 270, 168)])
        self.assertEqual(verdict["kind"], "art", verdict)

    LINES = (("NO WAIT DONT", 60), ("TAKE THOSE TWO", 88), ("THEY ARE THE ONLY", 116), ("WAY I CAN FIX", 144),
             ("ALL OF THIS NOW", 172))

    def paragraph(self, image):
        """Five lines of dark lettering; returns the detector mask (letters only) and the line quads."""
        letters = page(size=(image.shape[1], image.shape[0]))
        quads = []
        for text, y in self.LINES:
            write(image, text, (100, y), (0, 0, 0), 0.7)
            write(letters, text, (100, y), (0, 0, 0), 0.7)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            quads.append(quad(98, y - th - 3, 102 + tw, y + 4))
        return text_mask(letters, (255, 255, 255)), quads

    def strands(self, image):
        for x in (150, 205, 250, 290):
            strand = np.array([[x + 30, 10], [x + 12, 90], [x, 170], [x - 20, 250]], np.int32)
            cv2.polylines(image, [strand], False, (0, 0, 0), 2, cv2.LINE_AA)
        return image

    def test_lettering_on_paper_crossed_by_drawn_strokes_cleans_only_its_letters(self):
        # One Piece 1161 p5: a speech written on a white part of the drawing, with strands of
        # hair running between the lines.  The margin is mostly paper (0.91), so it was cleaned
        # as a bubble and the hair went with the letters.  It is still translated, but only
        # the letters are cleaned.
        image = self.strands(page(size=(420, 260)))
        mask, quads = self.paragraph(image)
        verdict = classify_region(image, mask, quads)
        self.assertGreaterEqual(verdict["interior_share"], quality.MIN_INTERIOR_SHARE, verdict)
        self.assertEqual(verdict["kind"], "tracos", verdict)
        allowed = quality.letters_area(image, mask, quads)
        self.assertTrue(allowed[mask > 0].all())                 # every letter is cleaned
        lines = quality._line_mask(image.shape, [np.asarray(q, np.float32) for q in quads]) > 0
        strand_ink = (image.min(axis=2) < 128) & ~cv2.dilate(lines.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        self.assertTrue(strand_ink.any())
        self.assertFalse(allowed[strand_ink].any())              # the strands between and around the lines stay
        # The new lettering is planned as if the line boxes were paper: the strands that
        # still cross them must not shrink its room.
        boxes, colour = quality.paper_under(image, quads)
        self.assertTrue(boxes[lines].all())
        self.assertTrue((colour >= 240).all(), colour)

    def test_light_outline_of_dark_letters_is_cleaned_with_them(self):
        # cap146 p178: black letters with a white outline on a lilac page crossed by speed
        # lines.  With the letters alone, the flat fill took the white outline for the paper
        # and painted white ghosts of the letters.
        image = page((235, 222, 240), (420, 260))
        mask, quads = self.paragraph(page(size=(420, 260)))
        outline = cv2.dilate(mask, np.ones((11, 11), np.uint8)) > 0  # thicker than LETTER_GROW
        image[outline] = 255
        image[mask > 0] = 0
        allowed = quality.letters_area(image, mask, quads)
        self.assertTrue(allowed[outline].all())
        lines = quality._line_mask(image.shape, [np.asarray(q, np.float32) for q in quads]) > 0
        far = ~cv2.dilate(lines.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
        self.assertFalse(allowed[far].any())                      # the page around stays

    def joined(self):
        """A letter, then a word whose letters touch along their feet, with the detector mask on their tops only."""
        image, letters = page(size=(300, 130)), page(size=(300, 130))
        for canvas in (image, letters):
            cv2.putText(canvas, "F", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, "EES", (64, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.line(canvas, (66, 79), (122, 79), (0, 0, 0), 3)
        mask = text_mask(letters, (255, 255, 255))
        mask[62:] = 0
        return image, mask, [quad(36, 54, 130, 84)]

    def test_letters_joined_into_one_piece_are_cleaned_whole(self):
        # Manga p22: the last line of a speech over the drawing, hand lettered with its letters
        # touching.  The detector marked only their tops; the joined letters were one piece
        # wider than a letter, so only the top half was cleaned and the rest stayed in English.
        image, mask, quads = self.joined()
        allowed = quality.letters_area(image, mask, quads)
        self.assertTrue(allowed[image.min(axis=2) < 128].all())

    def test_wide_piece_of_drawing_reaching_into_the_line_stays(self):
        # Neighbours: a piece of the drawing the mask grazes that runs out of the line box (the
        # top of a bottle under the letters), and thin hatching inside it, are not letters.
        image, mask, _ = self.joined()
        quads = [quad(36, 54, 210, 84)]  # the line box runs over both
        bottle = np.zeros(mask.shape, bool)
        bottle[78:128, 150:200] = True
        bottle[78:90, 160:190] = False
        hatch = np.zeros(mask.shape, bool)
        hatch[70, 135:200] = True
        image[bottle | hatch] = 0
        mask[78:80, 150:200] = 255
        mask[66:72, 135:150] = 255
        allowed = quality.letters_area(image, mask, quads)
        self.assertFalse(allowed[100:, 150:200].any())
        self.assertFalse(allowed[70, 175:200].any())  # past the rim of the mask

    def test_one_letter_word_the_mask_missed_is_cleaned(self):
        # Manga teste 2 p3: the "A" opening a caption over a panel frame was left out of the
        # detector mask, a word gap from the next word, and stayed alone on the page.
        image, letters = page(size=(300, 130)), page(size=(300, 130))
        for canvas in (image, letters):
            cv2.putText(canvas, "A", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, "WORD", (80, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
        mask = text_mask(letters, (255, 255, 255))
        mask[:, :70] = 0                                   # the detector missed the "A"
        # The neighbour that stays: a stroke as far from the word on the other side, out of the box.
        cv2.line(image, (186, 62), (196, 112), (0, 0, 0), 3)
        allowed = quality.letters_area(image, mask, [quad(36, 54, 182, 84)])
        self.assertTrue(allowed[:, :70][image[:, :70].min(axis=2) < 128].all())
        self.assertFalse(allowed[95:112, 188:200].any())

    def test_stroke_right_after_joined_letters_stays(self):
        # One Piece 1161 p5: a stroke of hatching right after a word of joined letters, half out
        # of the line box, was taken as the next letter on the row and smeared.
        image, mask, quads = self.joined()
        cv2.line(image, (128, 66), (140, 104), (0, 0, 0), 3)
        allowed = quality.letters_area(image, mask, quads)
        self.assertTrue(allowed[:, :124][image[:, :124].min(axis=2) < 128].all())
        self.assertFalse(allowed[96:106, 130:145].any())

    def logo(self):
        """Lettering five times taller than a speech, crossed by the lines of its ornaments."""
        image, letters = page(size=(800, 600)), page(size=(800, 600))
        for canvas in (image, letters):
            cv2.putText(canvas, "LOGO", (150, 420), cv2.FONT_HERSHEY_SIMPLEX, 5.0, (0, 0, 0), 28, cv2.LINE_AA)
        for x in (170, 260, 350, 440, 530):
            cv2.line(image, (x + 20, 150), (x - 20, 600), (0, 0, 0), 3, cv2.LINE_AA)
        return image, text_mask(letters, (255, 255, 255)), [quad(140, 271, 560, 434)]

    def test_logo_crossed_by_its_ornaments_is_a_drawn_title(self):
        # One Piece 1161 p2: the series logo on a blank page read as lettering crossed by
        # strokes; it was cleaned and written over as "One Piece".
        image, mask, quads = self.logo()
        self.assertEqual(classify_region(image, mask, quads)["kind"], "tracos")
        self.assertTrue(quality.drawn_title(image.shape, quads))
        # Speech over the drawing, and letters stacked one per row in a tall bubble, are not.
        speech = self.strands(page(size=(420, 260)))
        _, lines = self.paragraph(speech)
        self.assertFalse(quality.drawn_title(speech.shape, lines))
        self.assertFalse(quality.drawn_title((1145, 784), [quad(112, 370, 149, 572)]))  # Grand Blue 102 p20 "GUYS!"

    def test_tight_bubble_and_one_crossing_line_stay_interior(self):
        # The outline runs along the margin, and a panel border (Grand Blue 102 p3) or a
        # tail crosses it only on two sides: still a bubble.
        image = page(size=(420, 260))
        cv2.ellipse(image, (210, 118), (170, 100), 0, 0, 360, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.line(image, (205, 0), (205, 259), (0, 0, 0), 2, cv2.LINE_AA)
        mask, quads = self.paragraph(image)
        verdict = classify_region(image, mask, quads)
        self.assertEqual(verdict["kind"], "interior", verdict)
        self.assertEqual(verdict["strokes"], 2, verdict)  # the border, above and below the text

    def test_lettering_at_the_edge_of_the_image_is_classified(self):
        # Ink on the last row or column of the image (a webtoon slice cut under a bubble)
        # once made the stroke count read past the image and fail the whole page.
        image = page(size=(420, 260))
        mask, quads = self.paragraph(image)
        image, mask = image[:180, :215].copy(), mask[:180, :215].copy()
        image[179, :] = 120
        image[:, 214] = 120
        quads = [[[min(x, 214), min(y, 179)] for x, y in q] for q in quads]
        self.assertIn(classify_region(image, mask, quads)["kind"], ("interior", "art"))
        self.assertEqual(quality.crossing_strokes(np.array([10, 179]), np.array([214, 10]), mask > 0,
                                                  np.ones(mask.shape, np.uint8), 6, 20), 0)

    def test_empty_region_is_never_cleaned(self):
        self.assertEqual(classify_region(page(), None, [])["kind"], "art")


class SpacingTest(unittest.TestCase):
    def test_restores_space_after_punctuation(self):
        self.assertEqual(normalize_spacing("Sim,eu estava prestes a fazê-lo."), "Sim, eu estava prestes a fazê-lo.")
        self.assertEqual(normalize_spacing("Understood,Kaiser."), "Understood, Kaiser.")
        self.assertEqual(normalize_spacing("HARU,SOBRE"), "HARU, SOBRE")
        self.assertEqual(normalize_spacing("Também,vou mudar."), "Também, vou mudar.")
        self.assertEqual(normalize_spacing("Sério?Não acredito!Vamos"), "Sério? Não acredito! Vamos")
        self.assertEqual(normalize_spacing("Acabou.Agora vamos"), "Acabou. Agora vamos")

    def test_removes_space_before_punctuation(self):
        self.assertEqual(normalize_spacing("O quê ?  Não , obrigado ."), "O quê? Não, obrigado.")

    def test_keeps_numbers_and_ellipses(self):
        for text in ("Custa 3,5 moedas.", "Às 10:30 em ponto.", "Bem... talvez.", "Eu...", "V.S.O.P"):
            self.assertEqual(normalize_spacing(text), text)

    def test_drops_formatting_tags(self):
        # One Piece 1161 p12: the AI marked the stressed word as "<I>Tá</I>", lettered as written.
        self.assertEqual(normalize_spacing("<I>Tá</I> de brincadeira?!"), "Tá de brincadeira?!")
        self.assertEqual(normalize_spacing("Isso é <b>meu</b>!"), "Isso é meu!")
        for text in ("Eu te amo <3", "Use <nome> aqui.", "3 < 5 > 2"):
            self.assertEqual(normalize_spacing(text), text)

    def test_cjk_is_untouched(self):
        self.assertEqual(normalize_spacing("何、これ？"), "何、これ？")

    def test_compact_symbols_keeps_spaces_outside_cjk(self):
        original = lambda text: text.replace(", ", ",")
        compact = compact_symbols(original)
        self.assertEqual(compact("Sim, eu sei..."), "Sim, eu sei…")
        self.assertEqual(compact("はい、 そう"), original("はい、 そう"))


class WholeWordTest(unittest.TestCase):
    @staticmethod
    def width(font_size, text):
        return len(text) * font_size // 2

    def letter_splitting_engine(self, font_size, text, max_width, max_height, language, hyphenate):
        """Mimics the engine: a word wider than the box is cut at any letter."""
        lines, line = [], ""
        for word in text.split():
            while self.width(font_size, word) > max_width:
                cut = max(1, max_width * 2 // font_size)
                lines.append(word[:cut])
                word = word[cut:]
            candidate = f"{line} {word}".strip()
            if line and self.width(font_size, candidate) > max_width:
                lines.append(line)
                candidate = word
            line = candidate
        lines.append(line)
        return lines, [self.width(font_size, x) for x in lines]

    def test_engine_mimic_reproduces_the_bug(self):
        lines, _ = self.letter_splitting_engine(20, "O que está acontecendo?", 100, 80, "PTB", False)
        self.assertTrue(broken_words("O que está acontecendo?", lines), lines)

    def test_words_are_never_split_without_hyphenation(self):
        calc = whole_word_breaker(self.letter_splitting_engine, self.width)
        for text in ("O que está acontecendo?", "Understood, Kaiser.", "ABSOLUTAMENTE NÃO!",
                     "Nietzschean assumiu a torre"):
            lines, _ = calc(20, text, 100, 80, "PTB", False)
            self.assertFalse(broken_words(text, lines), (text, lines))

    def test_hyphenation_mode_is_left_to_the_engine(self):
        seen = []
        def engine(font_size, text, max_width, *rest):
            seen.append(max_width)
            return [text], [0]
        whole_word_breaker(engine, self.width)(20, "acontecendo", 50, 80, "PTB", True)
        self.assertEqual(seen, [50])


class PipelineHookTest(unittest.TestCase):
    """The same decision must drive translation, mask and rendering."""

    def page_with_bubble_and_art(self):
        image = noisy_art((600, 300))
        bubble(image, (150, 150), (130, 70), (240, 210, 220), (200, 60, 90))
        write(image, "NO WAY!", (95, 160), (200, 60, 90))
        write(image, "CLENCH", (390, 160), (90, 20, 90), 1.4)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[130:170, 90:215] = (np.abs(image[130:170, 90:215].astype(int) - [200, 60, 90]).sum(axis=2) < 90) * 255
        return image, mask

    def run_merge(self, ignore_bubble):
        import asyncio
        from types import SimpleNamespace
        from engine_compat import classify_regions
        image, mask = self.page_with_bubble_and_art()
        regions = [SimpleNamespace(name="bubble", lines=np.array([quad(92, 135, 212, 166)])),
                   SimpleNamespace(name="art", lines=np.array([quad(385, 120, 545, 168)]))]
        async def merge(self, config, ctx):
            return list(regions)
        ctx = SimpleNamespace(img_rgb=image, mask_raw=mask)
        config = SimpleNamespace(ocr=SimpleNamespace(ignore_bubble=ignore_bubble))
        kept = asyncio.run(classify_regions(merge)(None, config, ctx))
        return [r.name for r in kept], [r.name for r in ctx.mangalate_preserved]

    def test_art_text_is_removed_before_translation_and_reported(self):
        self.assertEqual(self.run_merge(8), (["bubble"], ["art"]))

    def test_allow_art_text_keeps_every_region(self):
        self.assertEqual(self.run_merge(0), (["bubble", "art"], []))

    def hatched_speech(self, text, dark=False, tone=False):
        import asyncio
        from types import SimpleNamespace
        from engine_compat import classify_regions
        image = page(size=(420, 260))
        if dark:
            image[:] = noisy_art((420, 260)) // 3
        mask, quads = BackgroundTest.paragraph(BackgroundTest, image)
        for x in range(60, 400, 20):  # hatching all around and between the lines
            cv2.line(image, (x, 0), (x - 40, 259), (0, 0, 0), 2)
        if tone:
            image[:] = 255
            for dy in (0, 1):
                for dx in (0, 1):
                    image[dy::4, dx::4] = 0  # screentone dots, 2 px every 4
            image[cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0] = 255  # the white outline of the letters
        image[mask > 0] = 0
        # The detector also marks the bits of hatching between the letters, as on the real page.
        boxes = quality._line_mask(image.shape, [np.asarray(q, np.float32) for q in quads]) > 0
        mask[boxes & (image.min(axis=2) < 128)] = 255
        region = SimpleNamespace(name="fala", text=text, lines=np.array(quads))
        async def merge(self, config, ctx):
            return [region]
        ctx = SimpleNamespace(img_rgb=image, mask_raw=mask)
        config = SimpleNamespace(ocr=SimpleNamespace(ignore_bubble=8))
        kept = asyncio.run(classify_regions(merge)(None, config, ctx))
        return [r.name for r in kept], region.mangalate_background

    def test_speech_over_hatching_on_a_light_page_is_translated(self):
        # One Piece 1161 p5 "WELL, CONSIDERING...": the hatching makes the margin art
        # (0.44), and the speech stayed in English.  Only its letters are cleaned now.
        kept, background = self.hatched_speech("WELL, I GUESS I DESERVE THIS TOO...")
        self.assertLess(background["interior_share"], quality.MIN_INTERIOR_SHARE)
        self.assertEqual((kept, background["kind"]), (["fala"], "tracos"))

    def test_sound_or_dark_art_under_the_letters_stays_as_drawn(self):
        self.assertEqual(self.hatched_speech("BAM")[0], [])
        self.assertEqual(self.hatched_speech("WELL, I GUESS I DESERVE THIS TOO...", dark=True)[0], [])
        # Grand Blue 102 p7: white-outlined letters over screentone; the white between the
        # dots is not paper, and cleaning only the letters smeared the tone.  Their white
        # outline is a halo: the tone is drawn back under it and the translation gets its own.
        kept, background = self.hatched_speech("WELL, I GUESS I DESERVE THIS TOO...", tone=True)
        self.assertEqual((kept, background.get("sobre_arte")), (["fala"], True))

    def haloed_speech(self, text, mode, halo=True, lost=False, texts=None, unmarked=False, bare=None,
                      ground=170, taller=0, kana_block=None, spill=0):
        """Dark letters with a white halo written straight over the drawing, no paper around."""
        import asyncio
        from types import SimpleNamespace
        from engine_compat import classify_regions, set_art_mode
        image = page(fill=(ground, ground, ground), size=(420, 260))
        stroke = (40, 40, 40) if ground > 100 else (220, 220, 220)  # speed lines on a black ground
        for x in range(-260, 420, 7):  # cross-hatched shading all over
            cv2.line(image, (x, 0), (x + 260, 259), stroke, 1)
            cv2.line(image, (x + 260, 0), (x, 259), stroke, 1)
        if bare is not None:  # paper from this column on
            image[:, bare:] = 255
        mask, quads = BackgroundTest.paragraph(BackgroundTest, page(size=(420, 260)))
        if halo:
            image[cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0] = 255
        image[mask > 0] = 0
        if spill:  # the detector marks the last line as one patch, running a few pixels past its box
            x0, y0, w, h = cv2.boundingRect(np.asarray(quads[-1], np.int32))
            mask = mask.copy()
            mask[y0 + 4:y0 + h + spill, x0 + 10:x0 + w - 10] = 255
        if unmarked:  # the detector missed the last line whole: on the page, not in its mask
            top = int(np.asarray(quads[-1])[:, 1].min()) - 2
            mask = mask.copy()
            mask[top:] = 0
        # Line boxes fitted to the letters reach a few pixels past the halo.
        quads = [np.asarray(q) + np.array([[0, -taller], [0, -taller], [0, taller], [0, taller]]) for q in quads]
        # The OCR lost the last line: its letters are on the page and in the mask, not in the block.
        region = SimpleNamespace(name="fala", text=text, lines=np.array(quads[:-1] if lost else quads), texts=texts)
        blocks = [region]
        if kana_block is not None:  # the lost line went into a block of drawn kana, read as these lines
            kana = np.asarray(quads[-1]) + np.array([[0, 40], [0, 40], [0, 40], [0, 40]])
            blocks.append(SimpleNamespace(name="efeito", text="".join(kana_block), texts=list(kana_block),
                                          lines=np.array([quads[-1], kana])))
        async def merge(self, config, ctx):
            return blocks
        ctx = SimpleNamespace(img_rgb=image, mask_raw=mask)
        config = SimpleNamespace(ocr=SimpleNamespace(ignore_bubble=8))
        set_art_mode(mode)
        try:
            kept = asyncio.run(classify_regions(merge)(None, config, ctx))
        finally:
            set_art_mode("preservar")
        return [r.name for r in kept], region.mangalate_background

    def test_haloed_speech_on_a_black_ground_is_translated_with_fitted_line_boxes(self):
        # Manga teste p22: a halo a few pixels wide over a black ground.  Once the line boxes
        # fitted the letters, 2 px taller, the margin around them was black, and the dark letters
        # were taken for light letters on black: the speech stayed in English.
        speech = "WELL, I GUESS I DESERVE THIS TOO..."
        kept, background = self.haloed_speech(speech, "traduzir", ground=15, taller=4)
        self.assertEqual((kept, background.get("sobre_arte")), (["fala"], True))
        self.assertEqual(self.haloed_speech(speech, "preservar", ground=15, taller=4)[0], ["fala"])

    def test_haloed_speech_whose_lost_line_went_into_a_kana_block_stays_as_drawn(self):
        # Manga teste p11: "SCISSORS", the end of "ROCK, PAPER-", was merged with the drawn
        # kana of the same cry.  Taken as that block's, its ink no longer held the speech back:
        # "Pedra, papel-" came out over a half-cleaned "SCISSORS".
        speech = "WELL, I GUESS I DESERVE THIS"
        kept, _ = self.haloed_speech(speech, "traduzir", lost=True, kana_block=["TOO...", "け"])
        self.assertEqual(kept, [])
        # A block of kana only is drawn lettering of its own: the speech beside it is translated.
        kept, _ = self.haloed_speech(speech, "traduzir", lost=True, kana_block=["じゃ", "け"])
        self.assertEqual(kept, ["fala"])

    def test_haloed_speech_over_the_drawing_is_translated_in_both_modes(self):
        # Speech with a white halo over the drawing, no balloon: the margin is all art.  Manga
        # teste p15, p22: preserving the art, five such speeches stayed in English, and the owner
        # prefers the translation with its own white halo, a smear behind the letters accepted.
        speech = "WELL, I GUESS I DESERVE THIS TOO..."
        for mode in ("preservar", "traduzir", "qualquer"):
            kept, background = self.haloed_speech(speech, mode)
            self.assertEqual((kept, background["kind"], background.get("sobre_arte")), (["fala"], "tracos", True))
        # A line of it was lost: translating the rest would invert or cut the sense, next to English.
        self.assertEqual(self.haloed_speech(speech, "preservar", lost=True)[0], [])
        # A line read as a scrap ("DP" for a whole line): its letters would go, its words with them.
        read = [t for t, _ in BackgroundTest.LINES]
        self.assertEqual(self.haloed_speech(speech, "preservar", texts=read)[0], ["fala"])
        self.assertEqual(self.haloed_speech(speech, "preservar", texts=read[:-1] + ["DP"])[0], [])

    def test_haloed_speech_the_detector_mask_runs_a_little_past_is_translated(self):
        # BC374 p13: the detector mask ran 6 px (0.35 line heights) under the last line of a
        # speech with a white halo over a dark drawing.  That ink, the bottom of the letters
        # and their halo, was taken for a line the OCR lost, and the speech stayed in English.
        speech = "WELL, I GUESS I DESERVE THIS TOO..."
        for spill in (4, 8):
            kept, background = self.haloed_speech(speech, "preservar", spill=spill)
            self.assertEqual((kept, background.get("sobre_arte")), (["fala"], True))
        # A lost line under it still holds the speech back, also with the mask running past it.
        self.assertEqual(self.haloed_speech(speech, "preservar", lost=True)[0], [])
        self.assertEqual(self.haloed_speech(speech, "preservar", lost=True, spill=8)[0], [])

    def test_speech_goes_on_takes_a_whole_line_not_the_edge_of_the_last_one(self):
        # BC374 p13: the mask of the last line ran 0.35 line heights past its box.  Manga teste
        # p11 and One Piece 1161 p7: a line lost between tight lines starts as close, at 0.03-0.2.
        lines = [quad(100, 40 + 20 * i, 300, 56 + 20 * i) for i in range(3)]
        mask = np.zeros((200, 400), np.uint8)
        for q in lines:
            mask[q[0][1] + 2:q[2][1] - 2, 105:295] = 255
        edge = mask.copy()
        edge[90:102, 110:290] = 255  # the last line's patch, to 0.35 line heights under the block
        self.assertFalse(quality.speech_goes_on(edge, lines, lines))
        lost = mask.copy()
        lost[99:113, 110:200] = 255  # a short line of its own from 0.2 to 1.05 line heights under it
        self.assertTrue(quality.speech_goes_on(lost, lines, lines))
        above = mask.copy()
        above[22:36, 110:200] = 255  # and one over it
        self.assertTrue(quality.speech_goes_on(above, lines, lines))
        joined = mask.copy()
        joined[90:113, 110:200] = 255  # a lost line in one patch with the last line: it runs a line past
        self.assertTrue(quality.speech_goes_on(joined, lines, lines))
        slivers = mask.copy()
        slivers[98:101, 110:200] = 255  # the detector marked only the tops of a lost line
        self.assertTrue(quality.speech_goes_on(slivers, lines, lines))
        close = mask.copy()
        close[97:104, 110:200] = 255  # letters of their own right under it, only 0.45 line heights tall
        self.assertTrue(quality.speech_goes_on(close, lines, lines))

    def test_haloed_speech_with_some_paper_around_gets_its_halo(self):
        # Manga teste p13, p15: letters with a halo, half of the lines on paper and the last ones
        # over a table or hair (44.5% of paper around).  With 20% or 42% of paper, as with none,
        # the speech is translated, and its translation gets the white halo the original had.
        speech = "WELL, I GUESS I DESERVE THIS TOO..."
        for bare in (250, 230):
            kept, background = self.haloed_speech(speech, "preservar", bare=bare)
            self.assertEqual((kept, background.get("sobre_arte")), (["fala"], True))

    def test_translate_everything_cleans_a_word_the_detector_missed_in_the_halo(self):
        # "PONG PERIL..." under a marked "PING-": the halo shows the letters the mask left out.
        speech = "WELL, I GUESS I DESERVE THIS TOO..."
        kept, background = self.haloed_speech(speech, "traduzir", unmarked=True)
        self.assertEqual((kept, background.get("sobre_arte")), (["fala"], True))
        image = page(fill=(170, 170, 170), size=(420, 260))
        mask, quads = BackgroundTest.paragraph(BackgroundTest, page(size=(420, 260)))
        image[cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0] = 255
        image[mask > 0] = 0
        last = np.zeros(mask.shape, bool)
        last[int(np.asarray(quads[-1])[:, 1].min()) - 2:] = True
        letters = (mask > 0) & last
        partial = mask.copy()
        partial[last] = 0
        paint, _ = quality.halo_paint(image, partial, quads)
        self.assertTrue(paint[letters].all())
        self.assertGreaterEqual(quality.halo_cover(image, partial, quads), quality.HALO_COVER)
        # Without a halo the same words are not taken from the drawing.
        plain = page(fill=(170, 170, 170), size=(420, 260))
        plain[mask > 0] = 0
        self.assertFalse(quality.halo_paint(plain, partial, quads)[0][letters].any())

    def test_a_thin_halo_the_detector_mask_covers_gives_its_own_white(self):
        # BC374 p13: a 2 px white halo on a small page, and a detector mask that covered it whole.
        # Measured around the mask, past the halo, its colour was the grey of the drawing (211),
        # and the translation got a grey halo.
        mask, quads = BackgroundTest.paragraph(BackgroundTest, page(size=(420, 260)))
        for ground in (90, 170):
            image = page(fill=(ground, ground, ground), size=(420, 260))
            image[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = 255
            image[mask > 0] = 0
            _, colour = quality.halo_paint(image, cv2.dilate(mask, np.ones((9, 9), np.uint8)), quads)
            self.assertGreaterEqual(min(colour), 245)
        # A cream halo the mask follows keeps its colour.
        image = page(fill=(90, 90, 90), size=(420, 260))
        image[cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0] = (235, 225, 200)
        image[mask > 0] = 0
        self.assertEqual(tuple(int(c) for c in quality.halo_paint(image, mask, quads)[1]), (235, 225, 200))

    def test_white_letters_with_a_dark_outline_get_no_white_halo(self):
        # Measured right next to the dark strokes, the white inside letters drawn white with a
        # dark outline was taken for a halo: on a dark drawing they got a white one and passed as
        # speech over it.  Only the light outside the letters is a halo.
        mask, quads = BackgroundTest.paragraph(BackgroundTest, page(size=(420, 260)))
        loose = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        for ground in (40, 90):
            image = page(fill=(ground, ground, ground), size=(420, 260))
            image[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = 0
            image[mask > 0] = 255
            _, colour = quality.halo_paint(image, loose, quads)
            self.assertLessEqual(max(colour), ground + 10)
            self.assertLess(quality.halo_cover(image, loose, quads), quality.HALO_COVER)
        # One line of thick letters whose insides ("A", "O", "D") hold a hole of their own.
        letters = np.zeros((160, 600), np.uint8)
        cv2.putText(letters, "WHAT ARE YOU DOING?!", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3)
        ys, xs = np.nonzero(letters)
        line = [quad(xs.min() - 2, ys.min() - 2, xs.max() + 2, ys.max() + 2)]
        image = np.full((160, 600, 3), 60, np.uint8)
        image[cv2.dilate(letters, np.ones((5, 5), np.uint8)) > 0] = 0
        image[letters > 0] = 255
        loose = cv2.dilate(letters, np.ones((11, 11), np.uint8))
        self.assertLessEqual(max(quality.halo_paint(image, loose, line)[1]), 70)
        self.assertLess(quality.halo_cover(image, loose, line), quality.HALO_COVER)

    def test_lines_unread_finds_empty_or_scrap_lines_only(self):
        wide, short = quad(20, 455, 213, 466), quad(564, 730, 596, 748)
        self.assertTrue(quality.lines_unread([wide], ["DP"]))
        self.assertTrue(quality.lines_unread([wide], [""]))
        self.assertFalse(quality.lines_unread([wide], ["TO COVER WHILE THE"]))
        self.assertFalse(quality.lines_unread([short], ["THE"]))
        self.assertFalse(quality.lines_unread([wide, short], ["DP"]))  # lines and texts do not match: no verdict

    def test_translate_everything_still_keeps_sounds_and_unreadable_letters(self):
        self.assertEqual(self.haloed_speech("BAM", "traduzir")[0], [])
        # Without the halo the dark letters sink into the drawing: the mask cannot be trusted.
        self.assertEqual(self.haloed_speech("WELL, I GUESS I DESERVE THIS TOO...", "traduzir", halo=False)[0], [])
        # Speech on paper is translated in both modes, and not listed as over the drawing.
        kept, background = self.hatched_speech("WELL, I GUESS I DESERVE THIS TOO...")
        self.assertEqual((kept, background.get("sobre_arte")), (["fala"], None))

    def test_speech_the_mask_misses_or_two_speeches_stay_as_drawn(self):
        image = page(size=(420, 260))
        mask, quads = BackgroundTest.paragraph(BackgroundTest, image)
        self.assertTrue(quality.speech_on_paper(image, mask, quads))
        # Grand Blue 106 p16: a tilted line the detector mask missed left an English ghost.
        missed = mask.copy()
        missed[40:100] = 0
        self.assertFalse(quality.speech_on_paper(image, missed, quads))
        # Manga teste p12: the mask held the last line only by a strip along its top.  The block
        # was still 86% marked; half of the line stayed in English under the translation.
        hair = image.copy()
        last = np.asarray(quads[-1])
        top, bottom, left = int(last[:, 1].min()), int(last[:, 1].max()), int(last[:, 0].min())
        for x in range(left, left + 50, 9):  # hair through its first letters: no letter on its own
            cv2.line(hair, (x - 20, bottom + 60), (x + 6, top + 4), (0, 0, 0), 2)
        strip = mask.copy()
        strip[top:bottom + 1, left:left + 50] = 0
        self.assertFalse(quality.speech_on_paper(hair, strip, quads))
        self.assertTrue(quality.speech_on_paper(hair, mask, quads))
        # Grand Blue 102 p33: two speeches side by side in one block, their lines interleaved.
        side = [quad(98, 40, 200, 64), quad(260, 40, 380, 64), quad(98, 70, 200, 94), quad(260, 70, 380, 94)]
        self.assertFalse(quality.speech_on_paper(image, mask, side))
        # Grand Blue 102 p4: a form drawn askew; the new lines are written level over it.
        centre = (210, 110)
        turn = cv2.getRotationMatrix2D(centre, 7, 1.0)
        tilted_image = cv2.warpAffine(image, turn, (420, 260), borderValue=(255, 255, 255))
        tilted_mask = cv2.warpAffine(mask, turn, (420, 260))
        tilted = [cv2.transform(np.asarray(q, np.float32).reshape(1, 4, 2), turn).reshape(4, 2) for q in quads]
        self.assertFalse(quality.speech_on_paper(tilted_image, tilted_mask, tilted))
        # Grand Blue 102 p20: "GUYS!" stacked one letter per row in a tall bubble came out tiny.
        stacked = page(size=(420, 260))
        letters = np.zeros(stacked.shape[:2], np.uint8)
        for i, ch in enumerate("GUYS!"):
            cv2.putText(letters, ch, (200, 45 + i * 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3)
        stacked[letters > 0] = 0
        self.assertFalse(quality.speech_on_paper(stacked, letters, [quad(190, 10, 235, 250)]))

    def test_letters_stacked_in_a_tall_bubble_are_a_bubble(self):
        # Grand Blue 102 p20: "GUYS!" one letter per row in a tall white bubble.  The box height
        # (200 px) was taken for the line height, the margin reached the art around the bubble,
        # and the speech stayed in English.
        image = noisy_art((300, 300))
        cv2.ellipse(image, (150, 150), (45, 135), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(image, (150, 150), (45, 135), 0, 0, 360, (0, 0, 0), 3)
        letters = np.zeros(image.shape[:2], np.uint8)
        for i, ch in enumerate("GUYS!"):
            cv2.putText(letters, ch, (138, 70 + i * 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 3)
        image[letters > 0] = 0
        quads = [quad(132, 45, 168, 250)]
        self.assertTrue(quality.stacked(quads))
        self.assertEqual(classify_region(image, letters, quads)["kind"], "interior")
        self.assertFalse(quality.stacked([quad(100, 40, 300, 70)]))

    def test_stacked_translation_is_written_one_capital_per_row(self):
        import lettering
        font = str(Path(__file__).resolve().parents[1] / "fonts" / "ComicNeue-Bold.ttf")
        plan = lettering.plan_stacked((112, 370, 149, 572), "Pessoal!", font, 8)
        self.assertEqual(plan["lines"], list("PESSOAL!"))
        x0, y0, x1, y1 = plan["box"]
        self.assertTrue(y1 - y0 <= (572 - 370) * lettering.STACK_ROOM + 2 and abs((x0 + x1) / 2 - 130.5) <= 1, plan)
        self.assertIsNone(lettering.plan_stacked((112, 370, 149, 380), "Pessoal!", font, 8))  # no room: as drawn

    def test_line_box_running_onto_a_wall_is_still_speech(self):
        # Grand Blue 106 p16: the box of "IN WINTER?" runs a few px onto the screentone of the
        # wall beside it; those dots are not letters the detector missed.
        image = page(size=(420, 260))
        mask, quads = BackgroundTest.paragraph(BackgroundTest, image)
        image[:, 300:] = 255
        for dy in (0, 1):
            for dx in (0, 1):
                image[dy::4, 300 + dx::4] = 0
        quads = [[[x0, y0], [max(x1, 310), y0], [max(x1, 310), y1], [x0, y1]] if i == 2 else q
                 for i, q in enumerate(quads) for (x0, y0), _, (x1, y1), _ in [q]]
        self.assertTrue(quality.speech_on_paper(image, mask, quads))

    def test_lettering_crossed_by_strokes_is_translated(self):
        import asyncio
        from types import SimpleNamespace
        from engine_compat import classify_regions
        image = BackgroundTest.strands(None, page(size=(420, 260)))
        mask, quads = BackgroundTest.paragraph(BackgroundTest, image)
        region = SimpleNamespace(name="tracos", lines=np.array(quads))
        async def merge(self, config, ctx):
            return [region]
        ctx = SimpleNamespace(img_rgb=image, mask_raw=mask)
        config = SimpleNamespace(ocr=SimpleNamespace(ignore_bubble=8))
        kept = asyncio.run(classify_regions(merge)(None, config, ctx))
        self.assertEqual([r.name for r in kept], ["tracos"])
        self.assertEqual(region.mangalate_background["kind"], "tracos")

    def test_lines_kept_as_drawn_are_never_cleaned(self):
        # Grand Blue 102 p4: the box of a translated title ran onto the small print of a form
        # kept as drawn, and its mask erased words of that print.
        from types import SimpleNamespace
        title = SimpleNamespace(lines=np.array([[[100, 20], [300, 20], [300, 66], [100, 66]]]))
        form = SimpleNamespace(lines=np.array([[[40, 60], [360, 60], [360, 74], [40, 74]],
                                               [[40, 78], [360, 78], [360, 92], [40, 92]]]))
        keep = quality.kept_lines((200, 400), [form], [title])
        self.assertTrue(keep[82, 50] and keep[66, 350])            # the small print stays...
        self.assertTrue(keep[63, 200])                             # ...also where the title box ran onto it
        self.assertFalse(keep[35, 200])                            # the title is cleaned
        self.assertTrue(keep[56, 350])                             # with a ring around the print...
        self.assertFalse(keep[56, 200])                            # ...that never reaches into the title
        # A kept box lying inside the translated lines is a duplicate of that speech, and a kept box
        # around the whole speech (read as a sound effect) is the same text: both cleaned with it.
        duplicate = SimpleNamespace(lines=np.array([[[120, 30], [280, 30], [280, 50], [120, 50]]]))
        self.assertFalse(quality.kept_lines((200, 400), [duplicate], [title]).any())
        around = SimpleNamespace(lines=np.array([[[90, 10], [310, 10], [310, 76], [90, 76]]]))
        self.assertFalse(quality.kept_lines((200, 400), [around], [title]).any())
        self.assertFalse(quality.kept_lines((200, 400), [], [title]).any())

    def test_tall_kept_column_does_not_unmask_the_speech_beside_it(self):
        # Grand Blue 106 p38: a tall vertical sound effect kept as drawn next to a bubble.  A ring
        # as wide as its "line height" (the whole column) took the overhanging tips, comma and
        # "!" of the speech out of the mask, and they stayed in English.
        from types import SimpleNamespace
        column = SimpleNamespace(lines=np.array([[[300, 20], [340, 20], [340, 420], [300, 420]]]))
        speech = SimpleNamespace(lines=np.array([[[120, 200], [280, 200], [280, 222], [120, 222]]]))
        keep = quality.kept_lines((450, 400), [column], [speech])
        self.assertTrue(keep[200, 320])                            # the column stays
        self.assertFalse(keep[226, 200])                           # a tail just under the speech box is still cleaned
        self.assertFalse(keep[210, 285])                           # and a "!" just past its end
        self.assertLessEqual(int(keep[200, 340:].sum()), quality.KEEP_RING_MAX + 1)  # the ring is a few px

    def test_stroke_crossing_both_boxes_goes_with_the_block_holding_most_of_it(self):
        # Grand Blue 102 p6: the box of a vertical sound effect kept as drawn ran over the bottom
        # of "SMILE" (translated): those letters stayed half masked.  Grand Blue 102 p4: the "y"
        # of the small print ran into the title's box and lost its tip.
        from types import SimpleNamespace
        gray = np.full((200, 300), 255, np.uint8)
        gray[60:80, 100:110] = 0                                   # a letter of the speech, its foot in the column box
        gray[110:150, 200:204] = 0                                 # a stroke of the kept print, its tip in the speech box
        speech = SimpleNamespace(lines=np.array([[[90, 58], [210, 58], [210, 76], [90, 76]]]))
        column = SimpleNamespace(lines=np.array([[[95, 74], [130, 74], [130, 190], [95, 190]]]))
        print_ = SimpleNamespace(lines=np.array([[[150, 116], [260, 116], [260, 150], [150, 150]]]))
        keep = quality.kept_lines(gray.shape, [column, print_], [speech], gray)
        self.assertFalse(keep[60:80, 100:110].any())               # the letter of the speech is cleaned whole
        self.assertTrue(keep[110:150, 200:204].all())              # the stroke of the print is kept whole
        self.assertTrue(keep[150, 112])                            # the rest of the column stays

    def test_drawn_title_stays_as_drawn(self):
        import asyncio
        from types import SimpleNamespace
        from engine_compat import classify_regions
        image, mask, quads = BackgroundTest.logo(None)
        region = SimpleNamespace(name="logo", lines=np.array(quads), text="LOGO")
        async def merge(self, config, ctx):
            return [region]
        ctx = SimpleNamespace(img_rgb=image, mask_raw=mask)
        config = SimpleNamespace(ocr=SimpleNamespace(ignore_bubble=8))
        kept = asyncio.run(classify_regions(merge)(None, config, ctx))
        self.assertEqual(kept, [])
        self.assertEqual(region.mangalate_background["kind"], "logo")
        self.assertEqual(ctx.mangalate_preserved, [region])
        # The same lettering read as a line of English is a big shout over speed lines: translated.
        shout = SimpleNamespace(name="grito", lines=np.array(quads), text="GET OUT!!")
        async def merge_shout(self, config, ctx):
            return [shout]
        ctx = SimpleNamespace(img_rgb=image, mask_raw=mask)
        kept = asyncio.run(classify_regions(merge_shout)(None, config, ctx))
        self.assertEqual([r.name for r in kept], ["grito"])
        self.assertEqual(shout.mangalate_background["kind"], "tracos")


class DetectionFallbackTest(unittest.TestCase):
    class Detector(str):
        @property
        def value(self):
            return str(self)

    def config(self, name):
        import copy
        detector = SimpleNamespaceCopy(detector=self.Detector(name), detection_size=2048)
        return SimpleNamespaceCopy(detector=detector)

    def run_detect(self, name, found):
        import asyncio
        from engine_compat import detection_fallback
        calls = []
        async def detect(self, config, ctx):
            calls.append((str(config.detector.detector), config.detector.detection_size))
            return (found.get(str(config.detector.detector), []), "mask", None)
        result = asyncio.run(detection_fallback(detect)(None, self.config(name), None))
        return result[0], calls

    def test_ctd_empty_page_retries_with_default_detector(self):
        lines, calls = self.run_detect("ctd", {"default": ["line"]})
        self.assertEqual(lines, ["line"])
        self.assertEqual(calls, [("ctd", 2048), ("default", 1536)])

    def test_ctd_with_text_or_other_detector_runs_once(self):
        self.assertEqual(self.run_detect("ctd", {"ctd": ["a"]})[1], [("ctd", 2048)])
        self.assertEqual(self.run_detect("default", {})[1], [("default", 2048)])

    def test_both_empty_keeps_original_result(self):
        lines, calls = self.run_detect("ctd", {})
        self.assertEqual((lines, len(calls)), ([], 2))


class SimpleNamespaceCopy:
    def __init__(self, **values):
        self.__dict__.update(values)

    def model_copy(self, deep=False):
        import copy
        return copy.deepcopy(self)


class LineRepairTest(unittest.TestCase):
    """Lines the detector mask covers but no line box does (TBATE 236 p6, Grand Blue 87 p3)."""

    LINES = ["THE KI", "RESTRAINER", "MUST'VE MAL-", "FUNCTIONED."]

    def bubble_mask(self):
        image = page((0, 0, 0), (420, 320))
        boxes = []
        for i, text in enumerate(self.LINES):
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            x, y = 210 - w // 2, 60 + i * 34
            cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            boxes.append((x - 2, y - h - 3, x + w + 2, y + 6))
        return np.ascontiguousarray(image[:, :, 0]), boxes

    def test_lines_two_blank_rows_apart_are_split(self):
        # Manga teste 2 p7: one box over "HEY, / NEXT / TERM!" with tight leading: only two blank
        # rows between "HEY," and "NEXT" (blank rows inside one line are tolerated up to ROW_GAP),
        # so they stayed one line twice as tall as "TERM!"; the OCR read "HEY," and "NEXT" was lost.
        mask = np.zeros((300, 300), np.uint8)
        for y0, y1 in ((137, 154), (156, 171), (175, 191)):
            for x in range(120, 170, 12):
                mask[y0:y1, x:x + 8] = 255
        others = []
        for y in (220, 250):  # other speeches of the page, letters of the same size
            mask[y:y + 17, 20:90] = 255
            others.append((18, y, 92, y + 17))
        repaired, changes = repair_lines(mask, [(109, 123, 177, 203)] + others)
        lines = sorted(box for box, source in repaired if source == 0)
        self.assertEqual([(b[1], b[3]) for b in lines], [(137, 154), (156, 171), (175, 191)], lines)
        # Lines of one row with a blank row or two inside (a broken stroke) stay whole.
        mask2 = np.zeros((300, 300), np.uint8)
        mask2[137:146, 120:170] = 255
        mask2[148:156, 120:170] = 255
        mask2[220:237, 20:90] = 255
        repaired, _ = repair_lines(mask2, [(110, 130, 180, 162), (18, 220, 92, 237)])
        self.assertEqual(len([b for b, source in repaired if source == 0]), 1)

    def test_box_of_small_lines_on_a_page_of_big_ones_is_split(self):
        # Manga teste 2 p9: a shout set the page's line height at 66 px; one detector box over a
        # bubble of four 26 px lines was never split (each row too short to count as a line), and
        # the OCR read two of the four lines.
        mask = np.zeros((900, 700), np.uint8)
        shout = []
        for k in range(6):  # the shout: six lines 66 px tall
            y = 300 + k * 80
            mask[y:y + 66, 380:640] = 255
            shout.append((378, y, 642, y + 66))
        rows = [(100, 126), (140, 166), (180, 206), (220, 246)]
        for y0, y1 in rows:
            for x in range(80, 200, 22):
                mask[y0:y1, x:x + 16] = 255
        repaired, changes = repair_lines(mask, [(70, 92, 210, 254)] + shout)
        lines = sorted(box for box, source in repaired if source == 0)
        self.assertEqual([(b[1], b[3]) for b in lines], rows, lines)
        # The shout's own lines stay as they were.
        self.assertEqual(sorted(box for box, source in repaired if source and source > 0), shout)

    def test_missing_line_is_added(self):
        mask, boxes = self.bubble_mask()
        repaired, changes = repair_lines(mask, boxes[:2] + boxes[3:])
        self.assertEqual([kind for kind, _, _ in changes], ["added"])
        added = [box for box, source in repaired if source is None]
        self.assertEqual(len(added), 1)
        self.assertTrue(boxes[2][1] <= added[0][1] < added[0][3] <= boxes[2][3])

    def test_stack_of_upright_letters_is_not_added_as_a_line(self):
        # Manga teste 2 p7: "A / SET / MEAL" written letter over letter on the drawing beside a
        # shout; three stacked letters, 12 px wide and 1.4 line heights tall, were added as one
        # line, joined to the shout and cleaned off the art.
        mask, boxes = self.bubble_mask()
        mask[174:220, 130:146] = 255   # the stack, under the speech: one letter wide, taller than a line
        repaired, changes = repair_lines(mask, boxes)
        self.assertEqual([box for box, source in repaired if source is None], [])
        # A short word just as tall, wider than one letter, is still a line the detector missed.
        mask2, _ = self.bubble_mask()
        mask2[174:220, 130:166] = 255
        repaired, _ = repair_lines(mask2, boxes)
        self.assertEqual(len([box for box, source in repaired if source is None]), 1)

    def test_line_whose_feet_a_loose_box_covers_is_added(self):
        # Grand Blue 102 p33: no box for "I'LL", and the loose box of "HAVE THE" under it covered its
        # feet, 36% of its ink: taken as read, the line was lost ("Troquem essas bebidas" for "I'll
        # have the drinks replaced").
        mask, boxes = self.bubble_mask()
        ink = np.flatnonzero((mask[:, boxes[0][0]:boxes[0][2]] > 0).any(axis=1))
        top, bottom = int(ink[0]), int(ink[ink < boxes[1][1]][-1])
        loose = (boxes[1][0], bottom - (bottom - top) // 4, boxes[1][2], boxes[1][3])
        repaired, changes = repair_lines(mask, [loose] + boxes[2:])
        # The line gets a box of its own rows, added or cut from the loose box: read once, whole.
        own = [box for box, _ in repaired if box[3] <= boxes[1][1] + 2]
        self.assertEqual(len(own), 1, repaired)
        self.assertTrue(boxes[0][1] <= own[0][1] and own[0][3] <= boxes[0][3] + 1, own)
        self.assertLessEqual(own[0][1], top + 1)
        # With a box of its own the line is read once, the loose box beside it or not.
        repaired, changes = repair_lines(mask, boxes[:1] + [loose] + boxes[2:])
        self.assertEqual([box for box, source in repaired if source is None], [])

    def test_box_holding_two_lines_is_split(self):
        mask, boxes = self.bubble_mask()
        both = (min(boxes[2][0], boxes[3][0]), boxes[2][1], max(boxes[2][2], boxes[3][2]), boxes[3][3])
        repaired, changes = repair_lines(mask, boxes[:2] + [both])
        self.assertEqual([kind for kind, _, _ in changes], ["split"])
        self.assertEqual(len(repaired), 4)

    def test_complete_page_is_untouched(self):
        mask, boxes = self.bubble_mask()
        repaired, changes = repair_lines(mask, boxes)
        self.assertEqual(changes, [])
        self.assertEqual([box for box, _ in repaired], boxes)

    def test_vertical_lettering_is_not_split(self):
        mask = np.zeros((300, 200), np.uint8)
        for i, letter in enumerate("BOOM"):
            cv2.putText(mask, letter, (90, 50 + i * 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 255, 3)
        lines = [(20, 20, 160, 40), (20, 250, 160, 270)]
        repaired, changes = repair_lines(mask, lines + [(85, 15, 125, 215)])
        self.assertEqual([c for c in changes if c[0] == "split"], [])

    def test_square_box_of_wide_lines_is_split(self):
        # One Piece 1153 p6 "YES, / MAJESTY / !!", Grand Blue 106 p22 "CON- / DOMS / ?!": one box as
        # tall as wide held three short lines; it was taken for vertical lettering, not split, and
        # the OCR dropped it.  Lines of one letter ("I" over "KNEW IT.") stay horizontal.
        mask = np.zeros((320, 300), np.uint8)
        lines = [(20, 20, 280, 40), (20, 280, 280, 300)]          # the page's usual lines
        rows = []
        for i, text in enumerate(["I", "KNEW", "IT."]):
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            x, y = 150 - w // 2, 120 + i * 34
            cv2.putText(mask, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
            rows.append((x, y - h, x + w, y))
        box = (min(r[0] for r in rows) - 4, rows[0][1] - 4, max(r[2] for r in rows) + 4, rows[-1][3] + 4)
        self.assertLessEqual(box[2] - box[0], box[3] - box[1])    # as tall as wide
        repaired, changes = repair_lines(mask, lines + [box])
        self.assertEqual([kind for kind, _, _ in changes if kind == "split"], ["split"])
        parts = sorted((b for b, source in repaired if source == 2), key=lambda b: b[1])
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(b[2] - b[0] >= b[3] - b[1] for b in parts), parts)  # all horizontal

    def test_far_away_blob_is_not_a_line(self):
        mask, boxes = self.bubble_mask()
        cv2.rectangle(mask, (20, 290), (90, 310), 255, -1)  # art far below the bubble
        _, changes = repair_lines(mask, boxes)
        self.assertEqual(changes, [])

    def big_and_small(self, small_lines):
        # Big shouted lettering sets the page line height; a small bubble far from it has no box.
        mask = np.zeros((520, 640), np.uint8)
        boxes = []
        for i, text in enumerate(["HOW CAN", "THIS BE", "SO HARD"]):
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
            x, y = 600 - w, 80 + i * 70
            cv2.putText(mask, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 4)
            boxes.append((x - 2, y - h - 3, x + w + 2, y + 4))
        small = []
        for i, text in enumerate(small_lines):
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            x, y = 90 - w // 2, 350 + i * 34
            cv2.putText(mask, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2)
            small.append((x, y - h, x + w, y))
        return mask, boxes, small

    def test_small_paragraph_on_a_page_of_big_lettering_is_added(self):
        # Grand Blue 102 p39: a three-line bubble in small letters next to a bubble
        # of big italic shouting was in the mask, but under half the page line height.
        mask, boxes, small = self.big_and_small(["DONT", "SAY", "MORE!"])
        repaired, changes = repair_lines(mask, boxes)
        added = sorted((box for box, source in repaired if source is None), key=lambda b: b[1])
        self.assertEqual(len(added), 3)
        for box, line in zip(added, small):
            self.assertTrue(line[1] - 2 <= box[1] < box[3] <= line[3] + 3, (box, line))

    def test_single_small_line_on_a_page_of_big_lettering_is_left(self):
        mask, boxes, _ = self.big_and_small(["SAY"])
        _, changes = repair_lines(mask, boxes)
        self.assertEqual(changes, [])

    def test_stacked_single_letters_on_a_page_of_big_lettering_are_left(self):
        # Letters stacked one per row (a vertical sound effect) are not a paragraph of lines.
        mask, boxes, _ = self.big_and_small([])
        for i, letter in enumerate("ABCD"):
            cv2.putText(mask, letter, (300, 300 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        _, changes = repair_lines(mask, boxes)
        self.assertEqual(changes, [])

    def lettered(self, lines, step=34):
        # Black letters on white, and the detector mask of the same letters.
        gray = np.full((320, 420), 255, np.uint8)
        ink = []
        for i, text in enumerate(lines):
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            x, y = 210 - w // 2, 60 + i * step
            alone = np.full_like(gray, 255)
            if not text:
                ink.append(None)
                continue
            cv2.putText(alone, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
            gray = np.minimum(gray, alone)
            rows, cols = np.flatnonzero((alone < 128).any(axis=1)), np.flatnonzero((alone < 128).any(axis=0))
            ink.append((int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))
        mask = np.where(gray < 128, 255, 0).astype(np.uint8)
        return gray, mask, ink

    def test_box_clipping_the_letters_is_fitted(self):
        # Grand Blue 102 pp. 27/47: a box a row or more short of the letters made the OCR drop the line.
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        x0, y0, x1, y1 = ink[1]
        boxes = [ink[0], (x0, y0 + 2, x1, y1 - 3), ink[2]]
        repaired, changes = repair_lines(mask, boxes)
        self.assertEqual([kind for kind, _, _ in changes], ["fit"])
        fitted = repaired[1][0]
        self.assertTrue(fitted[1] <= y0 and fitted[3] >= y1, fitted)
        self.assertLess(fitted[3] - fitted[1], (y1 - y0) + 4)  # still one line, not two

    def test_fitted_line_does_not_take_in_letters_stacked_beside_it(self):
        # Manga teste 2 p7: "A / SET / MEAL", letters stacked upright on the drawing, ran down
        # beside "HELL?"; the fitted box took in the "M" and "E" next to it (and the "M" of the
        # mask, grazing its last rows), and the cleaning wiped them off the art.
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        x0, y0, x1, y1 = ink[1]
        boxes = [ink[0], (x0, y0 + 2, x1, y1 - 3), ink[2]]
        stacked = gray.copy()
        for top in (y0, y0 + 11):   # two small letters, one over the other, inside the line's rows
            cv2.rectangle(stacked, (x0 - 10, top), (x0 - 4, top + 6), 0, 2)
        graze = mask.copy()
        graze[y1 - 3:y1 + 8, x0 - 13:x0 - 3] = 255   # mask ink in the last rows, running on below
        repaired, _ = repair_lines(graze, boxes, stacked)
        self.assertGreaterEqual(repaired[1][0][0], x0 - 2, repaired[1][0])
        # One letter the mask missed at the start of the line is still taken in ("MOUN" -> "AMOUNT").
        missed = gray.copy()
        cv2.putText(missed, "A", (x0 - 20, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
        repaired, _ = repair_lines(mask, boxes, missed)
        self.assertLessEqual(repaired[1][0][0], x0 - 15, repaired[1][0])

    def test_fitted_line_does_not_take_a_letter_of_a_slanted_stack_beside_it(self):
        # Manga teste 2 p2: "AHAHA" ran down a bubble outline beside "I'M ALWAYS", each letter
        # a step down and to the right; the fitted box took in the one in the line's rows, and
        # the cleaning wiped the laugh off.  The letters over it stand above the line's rows.
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        x0, y0, x1, y1 = ink[1]
        boxes = [ink[0], (x0, y0 + 2, x1, y1 - 3), ink[2]]
        laugh = gray.copy()
        h = y1 - y0
        for k in range(4):   # letter-sized blocks stepping down to the line's rows, past its end
            top = y0 + 2 - (3 - k) * 13
            left = x1 + 3 - (3 - k) * 3
            cv2.rectangle(laugh, (left, top), (left + 6, top + 8), 0, -1)
        repaired, _ = repair_lines(mask, boxes, laugh)
        self.assertLessEqual(repaired[1][0][2], x1 + 2, repaired[1][0])

    def test_line_cut_inside_a_word_is_one_line(self):
        # Manga teste 2 p3: a long caption came as "...ENJOYABLE FOU" and "R-PANEL STORY...", two
        # boxes end to end, read and translated as two speeches.
        gray, mask, ink = self.lettered(["REMARKABLE LONG-RANGE"])
        x0, y0, x1, y1 = ink[0]
        cut = (x0 + x1) // 2
        repaired, changes = repair_lines(mask, [(x0, y0, cut, y1), (cut + 1, y0 - 1, x1, y1 + 1)], gray)
        self.assertEqual(len(repaired), 1, repaired)
        self.assertIn("join", [kind for kind, _, _ in changes])
        # Two bubbles side by side, an outline between them, stay two lines even with boxes
        # reaching the outline.
        gray, mask, ink = self.lettered(["REMARKABLE          RANGE"])
        x0, y0, x1, y1 = ink[0]
        cols = np.flatnonzero((gray[y0:y1] < 128).any(axis=0))
        gaps = np.flatnonzero(np.diff(cols) > 30)
        left_end, right_start = int(cols[gaps[0]]) + 1, int(cols[gaps[0] + 1])
        wall = (left_end + right_start) // 2
        gray[y0 - 30:y1 + 30, wall:wall + 2] = 0
        apart = [(x0, y0, wall - 1, y1), (wall + 3, y0, x1, y1)]
        repaired, _ = repair_lines(np.where(gray < 128, 255, 0).astype(np.uint8), apart, gray)
        self.assertEqual(len(repaired), 2, repaired)

    def test_lone_letter_on_the_line_rows_a_word_gap_off_is_taken(self):
        # Manga teste 2 p3: the "A" of "A LIVELY AND ENJOYABLE..." stood a wide word gap before the
        # detector box and was left on the page.  A smaller mark that far off stays out.
        gray, mask, ink = self.lettered(["", "QUIET WATER", ""])
        x0, y0, x1, y1 = ink[1]
        page = gray.copy()
        h = y1 - y0
        page[y0:y1, x0 - h - 4:x0 - h + 6] = 0   # a full letter on the line's rows, ~a word gap off
        repaired, _ = repair_lines(mask, [ink[1]], page)
        self.assertLessEqual(repaired[0][0][0], x0 - h - 3, repaired[0][0])
        mark = gray.copy()
        mark[y0 + h // 3:y1 - h // 3, x0 - h - 4:x0 - h + 6] = 0   # a dash, not on the line's rows
        repaired, _ = repair_lines(mask, [ink[1]], mark)
        self.assertGreaterEqual(repaired[0][0][0], x0 - 2, repaired[0][0])

    def test_fitted_line_does_not_take_the_rows_of_the_next_line(self):
        # Manga teste 2 p7: two small lines with tight leading touch through a stroke; "WHY CAN'T
        # YOU" was fitted over the top of "AFFORD TO SPEND", whose box, cut to a sliver, was never read.
        mask = np.zeros((320, 420), np.uint8)
        big = []
        for i in range(3):  # the page's usual lines, taller than these two
            y = 30 + i * 30
            mask[y:y + 21, 60:360:9] = 255
            mask[y:y + 21, 61:360:9] = 255
            big.append((58, y, 362, y + 21))
        for y0, y1 in ((200, 214), (216, 230)):
            for x in range(100, 220, 8):
                mask[y0:y1, x:x + 4] = 255
        mask[212:218, 148:150] = 255  # the stroke joining them
        top, below = (100, 203, 220, 211), (100, 216, 220, 230)
        repaired, _ = repair_lines(mask, big + [top, below], 255 - mask)
        fitted = [box for box, _ in repaired][3:]
        self.assertLessEqual(fitted[0][3], below[1] + 1, fitted)  # the pixel of margin of every fit
        self.assertLessEqual(fitted[0][1], 200, fitted)       # its own first row is still taken in
        self.assertGreaterEqual(fitted[1][1], top[3] - 1, fitted)

    def test_lone_line_in_larger_letters_is_fitted(self):
        # Webtoon p26 and p36: "HOWEVER..." and "NO," alone in a caption, in letters larger than the
        # page's paragraphs.  The boxes stopped short of the last letters; one line of ink taller than
        # the page's usual line was taken for two and never fitted, and the OCR dropped both lines.
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        for text, scale in (("HOWEVER...", 1.5), ("NO,", 3.0)):
            page, lone = gray.copy(), np.full_like(gray, 255)
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
            cv2.putText(lone, text, (60, 300), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, 3)
            big = np.vstack([page, np.full((120, page.shape[1]), 255, np.uint8)])
            big[200:320] = np.minimum(big[200:320], lone[200:320])
            rows = np.flatnonzero((big[200:] < 128).any(axis=1)) + 200
            cols = np.flatnonzero((big[200:] < 128).any(axis=0))
            x0, y0, x1, y1 = int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
            clipped = (x0 + 3, y0 + 1, x1 - (x1 - x0) // 6, y1 - 4)  # misses the end and a row of the letters
            boxes = list(ink) + [clipped]
            repaired, changes = repair_lines(np.where(big < 128, 255, 0).astype(np.uint8), boxes, big)
            fitted = repaired[3][0]
            # The tail of the comma below the letters may stay out: the OCR reads the line without it.
            self.assertTrue(fitted[0] <= x0 and fitted[2] >= x1 and fitted[1] <= y0 and fitted[3] >= y1 - 6, (text, fitted))
            self.assertEqual([kind for kind, _, _ in changes], ["fit"], text)

    def test_small_line_touching_a_logo_is_not_fitted_as_a_large_line(self):
        # Webtoon credits p42: a line of small letters with a logo beside its end, reaching below
        # it, made one run of ink as tall as a line of large letters; the box grew over the logo and
        # the cleaning ate a corner of it.  Letters much shorter than the run are not one large line.
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        big = np.vstack([gray, np.full((120, gray.shape[1]), 255, np.uint8)])
        cv2.putText(big, "MADE BY STUDIO", (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
        rows = np.flatnonzero((big[200:] < 128).any(axis=1)) + 200
        cols = np.flatnonzero((big[200:] < 128).any(axis=0))
        x0, y0, x1, y1 = int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
        big[y0 + 8:y1 + 20, x1 + 3:x1 + 40] = 0  # the logo beside the last letter, reaching below the line
        box = (x0 + 3, y0 - 1, x1 + 10, y1 + 8)  # the line, and a strip of the logo
        repaired, changes = repair_lines(np.where(big < 128, 255, 0).astype(np.uint8), list(ink) + [box], big)
        self.assertEqual(repaired[3][0], box)  # never grown down and across over the logo

    def test_small_line_beside_a_solid_symbol_is_not_fitted_as_a_large_line(self):
        # The same with a solid symbol (a heart) in the box: it outweighs the letters by ink, but most
        # pieces of the run are the small letters.
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        big = np.vstack([gray, np.full((120, gray.shape[1]), 255, np.uint8)])
        cv2.putText(big, "I LOVE YOU", (60, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
        rows = np.flatnonzero((big[230:300] < 128).any(axis=1)) + 230
        cols = np.flatnonzero((big[230:300] < 128).any(axis=0))
        x0, y0, x1, y1 = int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
        mid = (y0 + y1) // 2
        cv2.circle(big, (x1 + 24, mid), 18, 0, -1)  # taller than the letters, with paper above and below
        box = (x0 + 2, mid - 20, x1 + 30, mid + 20)  # the line and most of the symbol
        repaired, changes = repair_lines(np.where(big < 128, 255, 0).astype(np.uint8), list(ink) + [box], big)
        self.assertEqual(repaired[3][0], box)

    def test_large_line_is_not_widened_over_a_drawing_beside_it(self):
        # Manga p32: "ANYHOW," in larger letters, with a small face drawn just left of the line and
        # reaching above and below it.  The wider letter spacing of large letters took the face into
        # the box; a piece without paper above and below the line is not a letter.
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        big = np.vstack([gray, np.full((120, gray.shape[1]), 255, np.uint8)])
        cv2.putText(big, "ANYHOW,", (120, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
        rows = np.flatnonzero((big[200:] < 128).any(axis=1)) + 200
        cols = np.flatnonzero((big[200:] < 128).any(axis=0))
        x0, y0, x1, y1 = int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
        cv2.ellipse(big, (x0 - 22, (y0 + y1) // 2), (12, (y1 - y0) // 2 + 14), 0, 0, 360, 0, -1)  # the face
        clipped = (x0 + 3, y0 + 1, x1 - (x1 - x0) // 6, y1 - 4)
        repaired, changes = repair_lines(np.where(big < 128, 255, 0).astype(np.uint8), list(ink) + [clipped], big)
        fitted = repaired[3][0]
        self.assertTrue(fitted[2] >= x1 - 8 and fitted[3] >= y1 - 6, fitted)  # the line is still fitted
        self.assertGreater(fitted[0], x0 - 10, fitted)  # but never over the face

    def test_two_large_lines_in_one_box_are_not_fitted_as_one(self):
        # The neighbour: two lines of large letters with a gap between them stay apart, never one box.
        gray = np.full((300, 420), 255, np.uint8)
        cv2.putText(gray, "SMALL ONE", (60, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
        cv2.putText(gray, "SMALL TWO", (60, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
        cv2.putText(gray, "BIG", (60, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
        cv2.putText(gray, "TWO", (60, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
        mask = np.where(gray < 128, 255, 0).astype(np.uint8)
        small = [(58, 20, 220, 44), (58, 50, 220, 74)]
        repaired, changes = repair_lines(mask, small + [(60, 140, 160, 232)], gray)
        for box, _ in repaired:
            self.assertLess(box[3] - box[1], 80, box)  # never one box over both large lines

    def test_box_clipping_a_line_that_touches_the_one_above_is_fitted(self):
        # Manga teste p15: tight leading joined the last line to the one above through a stray
        # mark; the box, 3 px short of the letters, was never fitted and the OCR read "DP".
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."], step=28)
        mask[ink[1][3] - 2:ink[2][1] + 2, 200:202] = 255  # the two lines touch through a mark
        x0, y0, x1, y1 = ink[2]
        boxes = [ink[0], ink[1], (x0, y0 + 2, x1, y1 - 3)]
        repaired, changes = repair_lines(mask, boxes, rebuild=True)
        self.assertEqual([kind for kind, _, _ in changes], ["valley"])
        fitted = repaired[2][0]
        self.assertTrue(fitted[1] <= y0 and fitted[3] >= y1, fitted)
        self.assertGreaterEqual(fitted[1], ink[1][3] - 3)  # the line above stays out
        # A box that holds its line is left as it is, touching or not.
        untouched, changes = repair_lines(mask, [ink[0], ink[1], (x0 - 1, y0 - 1, x1 + 1, y1 + 1)], rebuild=True)
        self.assertEqual(changes, [])
        # Preserving the art, the box is left as the detector drew it.
        _, changes = repair_lines(mask, boxes, rebuild=False)
        self.assertEqual(changes, [])

    def test_first_and_last_lines_half_in_the_mask_are_added(self):
        # Manga teste p4: the mask held the bottom of "IF I WIN," and the top of "IN DEBT."; with
        # no box, they were never read, and the speech stayed in English between them.
        gray, mask, ink = self.lettered(["IF I WIN,", "I'LL GET ONE", "MILLION YEN", "IN DEBT."], step=28)
        whole = mask.copy()
        first, last = ink[0], ink[3]
        mask[:first[3] - 6, :] = 0                   # only the bottom of the first line
        mask[last[1] + 9:, :] = 0                    # only the top of the last one
        boxes = [(x0 - 1, y0 - 1, x1 + 1, y1 + 1) for x0, y0, x1, y1 in ink[1:3]]
        repaired, changes = repair_lines(mask, boxes, gray, rebuild=True)
        added = sorted((box for box, source in repaired if source is None), key=lambda b: b[1])
        self.assertEqual(len(added), 2, changes)
        self.assertEqual({kind for kind, _, _ in changes}, {"edge"})
        for box, line in zip(added, (first, last)):
            self.assertTrue(box[0] <= line[0] and box[2] >= line[2] and box[1] <= line[1] and box[3] >= line[3],
                            (box, line))
            self.assertLess(box[3] - box[1], 1.4 * (line[3] - line[1]))
        _, changes = repair_lines(whole, [(x0 - 1, y0 - 1, x1 + 1, y1 + 1) for x0, y0, x1, y1 in ink], gray, rebuild=True)
        self.assertEqual(changes, [])
        # Preserving the art, the lines stay as the detector boxed them.
        _, changes = repair_lines(mask, boxes, gray, rebuild=False)
        self.assertEqual(changes, [])

    def test_rest_of_a_line_past_a_word_gap_widens_its_box(self):
        # Manga teste p4: the box held "I'LL GET" and the mask "ONE" past the word gap; read in a
        # box of its own, the line would come back twice.
        gray, mask, ink = self.lettered(["I'LL GET     ONE", "MILLION YEN"], step=24)
        x0, y0, x1, y1 = ink[0]
        gaps = np.flatnonzero(~mask[y0:y1, x0:x1].any(axis=0)) + x0
        end = int(max(g for g in gaps if g < x0 + 0.7 * (x1 - x0)))  # in the blank before "ONE"
        first = (x0 - 1, y0 - 1, end - 10, y1 + 1)
        line = ink[1]
        mask[y1 - 2:line[1] + 2, x1 - 12:x1 - 10] = 255  # "ONE" touches the line below, as letters of a bubble did
        repaired, changes = repair_lines(mask, [first, (line[0] - 1, line[1] - 1, line[2] + 1, line[3] + 1)], gray,
                                         rebuild=True)
        row = [box for box, _ in repaired if box[1] < y1 and box[3] > y0]
        self.assertEqual(len(row), 1, repaired)
        # Widened by the letters on the line's rows past the word gap, or by the mask's strip.
        self.assertTrue(any(kind in ("edge", "fit") and before == first and after == [row[0]]
                            for kind, before, after in changes), changes)
        self.assertGreaterEqual(row[0][2], x1 - 1)

    def test_strip_of_art_at_the_edge_of_a_block_is_not_a_line(self):
        # Hatching right above a block, partly in the mask: its strokes run longer than any letter.
        gray, mask, ink = self.lettered(["", "I'LL GET ONE", "MILLION YEN"], step=28)
        top = ink[1][1]
        for y in range(top - 24, top - 4, 3):
            cv2.line(gray, (ink[1][0] - 10, y), (ink[1][2] + 10, y + 2), 0, 1)
        mask[top - 10:top - 4, ink[1][0]:ink[1][2]] = 255
        boxes = [(x0 - 1, y0 - 1, x1 + 1, y1 + 1) for x0, y0, x1, y1 in ink[1:]]
        repaired, _ = repair_lines(mask, boxes, gray, rebuild=True)
        self.assertEqual([box for box, source in repaired if source is None], [])

    def test_last_line_under_a_thin_strip_of_mask_is_added(self):
        # Manga teste p22: the mask held one dashed row over the tops of "FEES...", a pixel short
        # of the letters; the line was never read, half cleaned, and its bottom stayed in English
        # under the translation.
        gray, mask, ink = self.lettered(["IT SEEMS LIKE", "FOR HOSPITAL", "FEES TO PAY"], step=28)
        last = ink[2]
        mask[last[1]:, :] = 0
        mask[last[1] - 2, last[0]:last[2]:2] = 255  # a dashed row, 2 px over the letters
        boxes = [(x0 - 1, y0 - 1, x1 + 1, y1 + 1) for x0, y0, x1, y1 in ink[:2]]
        repaired, changes = repair_lines(mask, boxes, gray, rebuild=True)
        added = [box for box, source in repaired if source is None]
        self.assertEqual(len(added), 1, changes)
        box = added[0]
        self.assertTrue(box[0] <= last[0] + 2 and box[2] >= last[2] - 2 and box[1] <= last[1] and box[3] >= last[3],
                        (box, last))

    def test_thin_strip_of_mask_over_hatching_is_not_a_line(self):
        # The same thin strip under a block, but over the hatching of the drawing: strokes cut by
        # the window looked like a row of letters of one height (One Piece 1161 p5).
        gray, mask, ink = self.lettered(["IT SEEMS LIKE", "FOR HOSPITAL"], step=28)
        x0, _, x1, bottom = ink[1]
        for x in range(x0 - 20, x1 + 20, 5):
            cv2.line(gray, (x, bottom + 5), (x + 12, bottom + 60), 0, 2)
        mask[bottom + 3, x0:x1:2] = 255
        boxes = [(a - 1, b - 1, c + 1, d + 1) for a, b, c, d in ink]
        repaired, _ = repair_lines(mask, boxes, gray, rebuild=True)
        self.assertEqual([box for box, source in repaired if source is None], [])

    def test_box_missing_the_first_letter_grows_over_the_page(self):
        # Grand Blue 102 p42: the mask missed the "A" of "AMOUNT" and the OCR read "MOUN".
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        x0, y0, x1, y1 = ink[1]
        mask[:, :x0 + 18] = 0  # the detector lost the first letter
        boxes = [ink[0], (x0 + 18, y0 - 1, x1 + 1, y1 + 1), ink[2]]
        repaired, _ = repair_lines(mask, boxes, gray)
        self.assertLessEqual(repaired[1][0][0], x0)
        unchanged, _ = repair_lines(mask, boxes)  # without the page, the mask alone decides
        self.assertEqual(unchanged[1][0][0], x0 + 18)

    def test_end_of_a_speed_line_beside_the_letters_is_not_a_letter(self):
        # Manga teste p22: a speed line stopping at the halo, as short as a letter, widened the box
        # over the black ground beside it; the speech was then taken for light letters on black.
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        x0, y0, x1, y1 = ink[1]
        cv2.line(gray, (x0 - 18, y1 - 2), (x0 - 5, y0 + 2), 0, 1)  # thin and slanted, inside the row
        boxes = [ink[0], (x0, y0 + 2, x1, y1 - 3), ink[2]]   # clipped: the box is fitted
        repaired, changes = repair_lines(mask, boxes, gray)
        self.assertEqual([kind for kind, _, _ in changes], ["fit"])
        self.assertGreaterEqual(repaired[1][0][0], x0 - 1)

    def test_drawing_right_after_the_line_is_not_a_letter(self):
        # Manga teste p4: bottles on a shelf right after "GO-AGAIN," widened the box over them;
        # the room planned for the translation came out pointed and the letters shrank.
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        x0, y0, x1, y1 = ink[1]
        gray[y0 - 12:y1 + 12, x1 + 3:x1 + 40] = 150             # the drawing's grey
        for x in range(x1 + 5, x1 + 38, 8):
            gray[y0 + 1:y1 - 1, x:x + 4] = 30                   # dark pieces, as tall as letters
        boxes = [ink[0], (x0, y0 + 2, x1, y1 - 3), ink[2]]      # clipped: the box is fitted
        repaired, changes = repair_lines(mask, boxes, gray)
        self.assertEqual([kind for kind, _, _ in changes], ["fit"])
        self.assertLessEqual(repaired[1][0][2], x1 + 1)

    def test_outline_next_to_the_line_is_not_a_letter(self):
        gray, mask, ink = self.lettered(["THE KI", "RESTRAINER", "FUNCTIONED."])
        x0, y0, x1, y1 = ink[1]
        cv2.line(gray, (x0 - 8, 10), (x0 - 8, 300), 0, 3)  # bubble outline, taller than any line
        boxes = [ink[0], (x0 - 1, y0 - 1, x1 + 1, y1 + 1), ink[2]]
        repaired, changes = repair_lines(mask, boxes, gray)
        self.assertEqual(changes, [])
        self.assertEqual([box for box, _ in repaired], boxes)

    def test_overlapping_boxes_are_cut_line_by_line(self):
        # Grand Blue 102 p20: one box over "NOW," and half the next line, another over the
        # next two lines; the OCR dropped the second and the bubble stayed half in English.
        gray, mask, ink = self.lettered(["NOW,", "HOLD", "ON.", "", "", "", "ANOTHER LINE", "AND ONE MORE"], step=26)
        ink = ink[:3] + ink[6:]
        first = (ink[0][0], ink[0][1], ink[0][2], ink[1][1] + 14)  # takes most of "HOLD" too
        second = (min(ink[1][0], ink[2][0]) - 4, ink[0][3] - 6, max(ink[1][2], ink[2][2]) + 4, ink[2][3] + 12)
        others = [(x0 - 1, y0 - 1, x1 + 1, y1 + 1) for x0, y0, x1, y1 in ink[3:]]  # one-line boxes elsewhere
        repaired, changes = repair_lines(mask, [first, second] + others)
        self.assertTrue({"refit", "trim"} & {kind for kind, _, _ in changes}, changes)
        boxes = sorted((box for box, _ in repaired if box[1] < ink[3][1] - 10), key=lambda b: b[1])
        self.assertEqual(len(boxes), 3)
        for box, line in zip(boxes, ink):
            self.assertTrue(box[1] <= line[1] + 1 and box[3] >= line[3] - 1 and box[3] - box[1] < 1.5 * (line[3] - line[1]),
                            (box, line))

    def test_box_of_one_line_and_a_sliver_of_the_next_is_cut_to_its_line(self):
        # Manga teste 2 p9: "NEXT" boxed with the top of "IS THE", and the box of "IS THE / RED"
        # starting halfway down "NEXT"; on a page whose shout set a large line height, "NEXT" kept
        # its tall box, was read as larger letters apart from its speech and left as art.
        gray, mask, ink = self.lettered(["", "", "", "", "SHOUT"], step=26)
        shout = cv2.resize(mask[ink[4][1] - 2:ink[4][3] + 2, ink[4][0] - 2:ink[4][2] + 2], None, fx=3, fy=3,
                           interpolation=cv2.INTER_NEAREST)
        _, small, lines = self.lettered(["THEN", "IT IS", "DONE"], step=26)
        page = np.zeros((450, 420), np.uint8)
        page[:120] = small[:120]
        shouts = []
        for y in (150, 225, 300, 375):   # the page's usual line is a shout's
            page[y:y + shout.shape[0], 10:10 + min(400, shout.shape[1])] = shout[:, :400]
            shouts.append((10, y, 10 + min(400, shout.shape[1]), y + shout.shape[0]))
        nxt, mid, low = lines
        own = (nxt[0] - 2, nxt[1] - 8, nxt[2] + 2, mid[1] + 6)   # with the top rows of the next line
        rest = (min(mid[0], low[0]) - 2, nxt[1] + 4, max(mid[2], low[2]) + 2, low[3] + 3)  # over most of the first line
        repaired, changes = repair_lines(page, [own, rest] + shouts)
        top = [box for box, _ in repaired if box[1] < nxt[3]]
        self.assertEqual(len(top), 1, repaired)
        self.assertLess(top[0][3] - top[0][1], 1.5 * (nxt[3] - nxt[1]), top)
        self.assertEqual(len([box for box, _ in repaired if box[1] < low[3] and box[3] > nxt[3]]), 2, repaired)

    def test_small_boxes_reaching_into_empty_rows_are_not_cut_again(self):
        # Manga teste 2 p4: in a small bubble on a page of shouts, the slanted boxes of two short
        # lines reached into the empty rows between them; cutting them again left boxes as tight
        # as the letters, the OCR dropped both and half of the speech stayed in English.
        gray, mask, ink = self.lettered(["", "", "", "", "SHOUT"], step=26)
        shout = cv2.resize(mask[ink[4][1] - 2:ink[4][3] + 2, ink[4][0] - 2:ink[4][2] + 2], None, fx=3, fy=3,
                           interpolation=cv2.INTER_NEAREST)
        _, small, lines = self.lettered(["GO ON TO", "SOMEWHERE"], step=50)
        page = np.zeros((450, 420), np.uint8)
        page[:120] = small[:120]
        shouts = []
        for y in (150, 225, 300, 375):   # the page's usual line is a shout's
            page[y:y + shout.shape[0], 10:10 + min(400, shout.shape[1])] = shout[:, :400]
            shouts.append((10, y, 10 + min(400, shout.shape[1]), y + shout.shape[0]))
        top, low = lines
        gap = low[1] - top[3]
        first = (top[0] - 2, top[1] - 2, top[2] + 2, top[3] + gap - 2)       # down into the gap
        second = (low[0] - 2, top[3] - 1, low[2] + 2, low[3] + 2)            # up to the end of the line above
        repaired, changes = repair_lines(page, [first, second] + shouts)
        self.assertNotIn("refit", [kind for kind, _, _ in changes])
        for line in lines:
            self.assertTrue(any(b[1] < line[1] - 1 and b[3] > line[3] + 1 and b[0] <= line[0] and b[2] >= line[2]
                                for b, _ in repaired), (line, repaired))

    def test_tilted_paragraph_boxes_are_left_alone(self):
        # Grand Blue 102 p3: boxes of a tilted paragraph overlap a little; none holds two lines.
        gray, mask, ink = self.lettered(["I JUST KNOW", "IT WILL COME", "BACK TO US"], step=24)
        boxes = [(x0 - 2, y0 - 2, x1 + 2, y1 + 8) for x0, y0, x1, y1 in ink]  # each reaches into the next line
        _, changes = repair_lines(mask, boxes)
        self.assertNotIn("refit", [kind for kind, _, _ in changes])

    def big_lines(self):
        # Small lettering elsewhere sets the page line height; two big lines touch through a few pixels.
        mask = np.zeros((420, 640), np.uint8)
        small = []
        for i in range(4):
            cv2.putText(mask, "SMALL TEXT", (20, 40 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
            small.append((18, 40 + i * 26 - 18, 170, 40 + i * 26 + 4))
        cv2.putText(mask, "STUFF", (300, 220), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 255, 12)
        cv2.putText(mask, "IS IT", (300, 290), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 255, 12)
        rows = np.flatnonzero(mask[150:, 280:].any(axis=1)) + 150
        return mask, small, rows

    def test_touching_big_lines_are_cut_at_the_valley(self):
        # Grand Blue 102 p31: "96%," and "ISN'T IT?" touch through their outlines; one box held both.
        mask, small, rows = self.big_lines()
        gap = rows[0] + int(np.argmin([mask[y, 280:].sum() for y in range(rows[0] + 30, rows[-1] - 30)])) + 30
        mask[gap - 1:gap + 1, 400:404] = 255  # the lines touch at a few pixels
        top, bottom = (296, rows[0] - 2, 520, gap + 6), (296, gap - 6, 520, rows[-1] + 2)
        repaired, changes = repair_lines(mask, small + [top, bottom])
        big = sorted((b for b, _ in repaired if b[1] > 140), key=lambda b: b[1])
        self.assertEqual(len(big), 2, big)
        self.assertLessEqual(big[0][3], gap + 1)
        self.assertGreaterEqual(big[1][1], gap - 1)

    def test_line_cut_again_keeps_its_letters_past_the_boxes(self):
        # Grand Blue 102 p31: the boxes stopped before the last word of "ISN'T IT?"; cut again
        # inside them, the line lost the word and the translation lost its tag question.
        mask, small, rows = self.big_lines()
        gap = rows[0] + int(np.argmin([mask[y, 280:].sum() for y in range(rows[0] + 30, rows[-1] - 30)])) + 30
        mask[gap - 1:gap + 1, 400:404] = 255
        end = int(np.flatnonzero(mask[gap:rows[-1] + 1, :].any(axis=0))[-1]) + 1
        # The boxes end inside the last word, past a word gap.
        top, bottom = (296, rows[0] - 2, end - 30, gap + 6), (296, gap - 6, end - 30, rows[-1] + 2)
        repaired, _ = repair_lines(mask, small + [top, bottom])
        big = sorted((b for b, _ in repaired if b[1] > 140), key=lambda b: b[1])
        self.assertEqual(len(big), 2, big)
        self.assertGreaterEqual(big[1][2], end - 1)

    def test_one_big_line_is_not_a_staircase(self):
        # Grand Blue 102 p31: "...THIS" in letters twice the page line height was cut into
        # "THIS" and "..." as if it were two offset lines.
        mask, small, rows = self.big_lines()
        mask[230:, :] = 0  # only "STUFF"
        cv2.circle(mask, (292, 214), 5, 255, -1)  # a dot at the bottom left, like "..."
        line = np.flatnonzero(mask[150:, 280:].any(axis=1)) + 150
        box = (284, int(line[0]) - 2, 520, int(line[-1]) + 3)
        repaired, changes = repair_lines(mask, small + [box])
        self.assertNotIn("split", [kind for kind, _, _ in changes])

    def test_hook_replaces_textlines_before_ocr(self):
        import asyncio
        import types
        from types import SimpleNamespace
        from engine_compat import repair_textlines

        class Quad:
            def __init__(self, pts, text, prob):
                self.pts, self.text, self.prob, self.direction = np.asarray(pts), text, prob, "h"
        fake = types.ModuleType("manga_translator.utils")
        fake.Quadrilateral = Quad
        package = types.ModuleType("manga_translator")
        package.utils = fake
        mask, boxes = self.bubble_mask()
        lines = [Quad(quad(*b), "", 0.9) for i, b in enumerate(boxes) if i != 2]
        async def detect(self, config, ctx):
            return lines, mask, mask
        ctx = SimpleNamespace(img_rgb=np.zeros(mask.shape + (3,), np.uint8))
        saved = {k: sys.modules.get(k) for k in ("manga_translator", "manga_translator.utils")}
        sys.modules.update({"manga_translator": package, "manga_translator.utils": fake})
        try:
            result = asyncio.run(repair_textlines(detect)(None, None, ctx))
        finally:
            for key, value in saved.items():
                if value is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = value
        self.assertEqual(len(result[0]), 4)
        self.assertEqual(len(ctx.mangalate_line_repairs), 1)
        self.assertIs(result[1], mask)

    def run_hook(self, mask, lines, image=None, mode="preservar"):
        import asyncio
        import types
        from types import SimpleNamespace
        from engine_compat import repair_textlines
        fake = types.ModuleType("manga_translator.utils")
        fake.Quadrilateral = self.Quad
        package = types.ModuleType("manga_translator")
        package.utils = fake
        from engine_compat import set_art_mode
        async def detect(self, config, ctx):
            return lines, mask, mask
        ctx = SimpleNamespace(img_rgb=np.zeros(mask.shape + (3,), np.uint8) if image is None else image)
        saved = {k: sys.modules.get(k) for k in ("manga_translator", "manga_translator.utils")}
        sys.modules.update({"manga_translator": package, "manga_translator.utils": fake})
        set_art_mode(mode)
        try:
            return asyncio.run(repair_textlines(detect)(None, None, ctx))[0]
        finally:
            set_art_mode("preservar")
            for key, value in saved.items():
                if value is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = value

    class Quad:
        def __init__(self, pts, text, prob, direction="h"):
            self.pts, self.text, self.prob, self.direction = np.asarray(pts), text, prob, direction

    def haloed_lines(self, lines, halo=True, marked=(1, 3), ground=30):
        # Dark letters with a white halo over a dark drawing of thin light streaks, no balloon.
        gray, _, ink = self.lettered(lines, step=28)
        letters = gray < 128
        page = np.full_like(gray, ground)
        page[:, ::6] = 220  # the streaks
        if halo:
            page[cv2.dilate(letters.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 255
        page[letters] = 0
        # The detector marked only the middle lines; the first and the last have no mask and no box.
        mask = np.zeros_like(gray)
        for x0, y0, x1, y1 in ink[slice(*marked)]:
            mask[y0:y1, x0:x1] = 255
        boxes = [(x0 - 1, y0 - 1, x1 + 1, y1 + 1) for x0, y0, x1, y1 in ink[slice(*marked)]]
        return page, mask, boxes, ink

    def test_lines_of_a_haloed_speech_without_mask_are_found_by_their_halo(self):
        # Manga teste p11: "...I'LL" over the speech and "FEELING." under it had no mask and no
        # box; the speech stayed as drawn, in English.  A row of letters in the halo right above
        # or below the block is one of its lines.
        page, mask, boxes, ink = self.haloed_lines(["SO I", "GUESS WE", "WALK HOME", "TONIGHT."])
        repaired, _ = repair_lines(mask, boxes, page, rebuild=True)
        found = sorted((b for b, source in repaired if source is None), key=lambda b: b[1])
        self.assertEqual(len(found), 2, found)
        for box, line in zip(found, [ink[0], ink[3]]):
            self.assertTrue(box[0] <= line[0] + 2 and box[2] >= line[2] - 2 and abs(box[1] - line[1]) <= 3
                            and abs(box[3] - line[3]) <= 3, (box, line))

    def test_letters_without_halo_or_far_from_the_speech_are_not_its_lines(self):
        # Without the halo the letters sink into the drawing; a speech two lines up is another one.
        page, mask, boxes, _ = self.haloed_lines(["SO I", "GUESS WE", "WALK HOME", "TONIGHT."], halo=False)
        self.assertEqual([b for b, source in repair_lines(mask, boxes, page, rebuild=True)[0] if source is None], [])
        page, mask, boxes, ink = self.haloed_lines(["FAR AWAY", "", "SO I", "GUESS WE", "WALK HOME"], marked=(2, 4))
        found = [b for b, source in repair_lines(mask, boxes, page, rebuild=True)[0] if source is None]
        self.assertEqual(len(found), 1, found)  # the line under it, not the far one
        self.assertGreater(found[0][1], boxes[-1][3] - 2)

    def test_line_on_paper_the_detector_missed_whole_is_found_under_its_neighbour(self):
        # Webtoon p3: "I DIDN'T / THINK THAT..." in a caption with no balloon; only the first line
        # had mask and box, and the second stayed in English.  The row of letters right under it,
        # longer than it, is its next line, read to its first and last letters.
        gray, _, ink = self.lettered(["I SAID", "THAT IS NOT IT..."], step=26)
        mask = np.zeros_like(gray)
        x0, y0, x1, y1 = ink[0]
        mask[y0:y1, x0:x1] = 255
        repaired, _ = repair_lines(mask, [(x0 - 1, y0 - 1, x1 + 1, y1 + 1)], gray, rebuild=True)
        found = [b for b, source in repaired if source is None]
        self.assertEqual(len(found), 1, found)
        line = ink[1]
        self.assertTrue(found[0][0] <= line[0] + 1 and found[0][2] >= line[2] - 1
                        and abs(found[0][1] - line[1]) <= 3 and abs(found[0][3] - line[3]) <= 3, (found, line))

    def test_far_or_smaller_letters_under_a_line_on_paper_are_not_its_lines(self):
        # A speech two lines down is another one; a line of small print under a title is not its line.
        gray, _, ink = self.lettered(["I SAID", "", "THAT IS NOT IT..."], step=26)
        mask = np.zeros_like(gray)
        x0, y0, x1, y1 = ink[0]
        mask[y0:y1, x0:x1] = 255
        boxes = [(x0 - 1, y0 - 1, x1 + 1, y1 + 1)]
        self.assertEqual([b for b, source in repair_lines(mask, boxes, gray, rebuild=True)[0] if source is None], [])
        cv2.putText(gray, "PRINTED IN THE CITY", (x0 - 20, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
        self.assertEqual([b for b, source in repair_lines(mask, boxes, gray, rebuild=True)[0] if source is None], [])

    @staticmethod
    def shout(big, first=None, last=None):
        """A page of small speech and a shout in letters near twice its size, one word a line.

        The detector mask holds every line; only "HEAD" has a box.  ``first`` and ``last`` draw
        something else in place of the first and the last word.  Returns (gray, mask, boxes, ink)."""
        gray = np.full((560, 420), 255, np.uint8)
        boxes, ink = [], []
        for i, text in enumerate(["WE WENT", "HOME AT", "NIGHT."]):  # the page's speech sets the line height
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.putText(gray, text, (40, 40 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
            boxes.append((39, 40 + 26 * i - h - 1, 41 + w, 40 + 26 * i + 3))
        for i, text in enumerate(big):
            alone = np.full_like(gray, 255)
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
            y = 200 + 56 * i
            if i == 0 and first is not None:
                first(alone, y)
            elif i == len(big) - 1 and last is not None:
                last(alone, y)
            else:
                cv2.putText(alone, text, (210 - w // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 4)
            rows, cols = np.flatnonzero((alone < 128).any(axis=1)), np.flatnonzero((alone < 128).any(axis=0))
            ink.append((int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))
            gray = np.minimum(gray, alone)
        mask = np.where(gray < 128, 255, 0).astype(np.uint8)
        x0, y0, x1, y1 = ink[1]
        return gray, mask, boxes + [(x0 - 1, y0 - 1, x1 + 1, y1 + 1)], ink

    def test_lines_of_a_shout_in_larger_letters_around_its_one_box_are_found(self):
        # Grand Blue 106 p25: "MY / BRAIN / CAN'T / KEEP / UP / WITH..." in letters a half taller
        # than the page's speech, and boxes only in the middle.  The mask of "MY", taller than two
        # of the page's lines, was taken for a staircase and dropped; "UP", under a line found in
        # the mask too, was near no box, and the shout lost its first and last lines.
        gray, mask, boxes, ink = self.shout(["MY", "HEAD", "IS", "OK"])
        found = sorted((b for b, source in repair_lines(mask, boxes, gray, rebuild=True)[0] if source is None),
                       key=lambda b: b[1])
        self.assertEqual(len(found), 3, found)
        for box, line in zip(found, [ink[0], ink[2], ink[3]]):
            self.assertTrue(box[0] <= line[0] + 1 and box[2] >= line[2] - 1 and abs(box[1] - line[1]) <= 3
                            and abs(box[3] - line[3]) <= 3, (box, line))

    def test_a_drawn_head_or_one_glyph_by_a_shout_is_not_one_of_its_lines(self):
        # Grand Blue 106 p49: a small head drawn in the mask, as tall as a large line; One Piece 1161
        # p4: one kana under a line of a sound.  A line found this way holds two letters or more.
        def head(page, y):
            cv2.circle(page, (210, y - 18), 20, 0, 3)
            page[y - 26:y - 20, 200:204] = 0
            page[y - 26:y - 20, 216:220] = 0
        def bar(page, y):
            page[y - 36:y, 200:236] = 0
        gray, mask, boxes, ink = self.shout(["MY", "HEAD", "IS", "OK"], first=head, last=bar)
        found = [b for b, source in repair_lines(mask, boxes, gray, rebuild=True)[0] if source is None]
        self.assertEqual(len(found), 1, found)  # "IS" only
        self.assertTrue(abs(found[0][1] - ink[2][1]) <= 3, (found, ink))

    def test_letters_of_another_size_by_a_line_just_added_are_not_chained_to_it(self):
        # A sound effect in much bigger letters right under the shout is not one of its lines.
        def sound(page, y):
            cv2.putText(page, "BAM", (150, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 0, 6)
        gray, mask, boxes, ink = self.shout(["MY", "HEAD", "IS", "OK"], last=sound)
        found = sorted((b for b, source in repair_lines(mask, boxes, gray, rebuild=True)[0] if source is None),
                       key=lambda b: b[1])
        self.assertEqual(len(found), 2, found)  # "MY" and "IS"
        self.assertTrue(abs(found[1][1] - ink[2][1]) <= 3, (found, ink))

    @staticmethod
    def blob(page, boxes):
        """The detector mask over a speech on the drawing: one blob over all its lines."""
        mask = np.zeros_like(page)
        mask[min(b[1] for b in boxes):max(b[3] for b in boxes), min(b[0] for b in boxes):max(b[2] for b in boxes)] = 255
        return mask

    def test_box_short_of_a_haloed_line_grows_over_its_halo_letters(self):
        # Manga teste p11: the box of "GET USED" left out its first and last letters ("ET USE"),
        # and Grand Blue 106 p27 the "KE" of "LOOK LIKE", which stayed in English.  Letters in
        # the halo right beside a line, as tall as its own, are the rest of it.
        page, _, _, ink = self.haloed_lines(["SO I", "GUESS WE", "WALK HOME"], marked=(0, 3))
        boxes = [(x0 - 1, y0 - 1, x1 + 1, y1 + 1) for x0, y0, x1, y1 in ink]
        boxes[1] = (boxes[1][0], boxes[1][1], boxes[1][2] - 22, boxes[1][3])  # "GUESS W"
        boxes[2] = (boxes[2][0] + 16, boxes[2][1], boxes[2][2], boxes[2][3])  # "ALK HOME"
        mask = self.blob(page, boxes)
        repaired = sorted((b for b, _ in repair_lines(mask, boxes, page, rebuild=True)[0]), key=lambda b: b[1])
        self.assertEqual(len(repaired), 3, repaired)
        for box, line in zip(repaired, ink):
            self.assertTrue(box[0] <= line[0] and box[2] >= line[2], (box, line))

    def test_box_beside_letters_without_halo_or_past_a_gap_keeps_its_size(self):
        page, _, _, ink = self.haloed_lines(["SO I", "GUESS WE", "WALK HOME"], marked=(0, 3), halo=False)
        boxes = [(x0 - 1, y0 - 1, x1 + 1, y1 + 1) for x0, y0, x1, y1 in ink]
        boxes[1] = (boxes[1][0], boxes[1][1], boxes[1][2] - 22, boxes[1][3])
        mask = self.blob(page, boxes)
        self.assertEqual(sorted(b for b, _ in repair_lines(mask, boxes, page, rebuild=True)[0]), sorted(boxes))
        # Another word in the halo on the same row, past more than a word gap: another speech.
        page, _, _, ink = self.haloed_lines(["SO I", "GUESS WE", "WALK HOME"], marked=(0, 3))
        x0, y0, x1, y1 = ink[1]
        word = np.zeros_like(page)
        cv2.putText(word, "OK", (x1 + 40, y1 - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        page[cv2.dilate(word, np.ones((7, 7), np.uint8)) > 0] = 255
        page[word > 0] = 0
        boxes = [(a - 1, b - 1, c + 1, d + 1) for a, b, c, d in ink]
        mask = self.blob(page, boxes)
        self.assertEqual(sorted(b for b, _ in repair_lines(mask, boxes, page, rebuild=True)[0]), sorted(boxes))
        # Grand Blue 106 p32: a small face with toned hair, drawn in a white outline right beside a
        # line, and a light tone right after another: neither is a letter of the row.
        page, _, _, ink = self.haloed_lines(["SO I", "GUESS WE", "WALK HOME"], marked=(0, 3))
        x0, y0, x1, y1 = ink[1]
        lh = y1 - y0
        face = np.zeros_like(page)
        cv2.ellipse(face, (x1 + 6 + lh // 2, (y0 + y1) // 2), (lh // 2, lh // 2), 0, 0, 360, 255, -1)
        face[y0:y1, x1:x1 + 2 * lh][1::4, 1::4] = 0  # the light dots of its tone
        page[cv2.dilate(face, np.ones((7, 7), np.uint8)) > 0] = 255
        page[face > 0] = 0
        x0, y0, x1, y1 = ink[2]
        page[y0 - 3:y1 + 3, x1:x1 + lh] = 255
        page[y0 - 3:y1 + 3, x1:x1 + lh][2::4, 4::4] = 0  # its dots
        boxes = [(a - 1, b - 1, c + 1, d + 1) for a, b, c, d in ink]
        mask = self.blob(page, boxes)
        self.assertEqual(sorted(b for b, _ in repair_lines(mask, boxes, page, rebuild=True)[0]), sorted(boxes))

    def test_letters_and_halo_of_a_speech_over_the_drawing_are_cleaned_whole(self):
        # Manga teste p11: "...I'LL" and "FEELING." had no detector mask; the cleaning took them
        # only by chance (pure black next to the masked letters, read as an outline) and a box
        # a few pixels wider left their halo on the page.  A dark letter enclosed by the light
        # halo on a line is cleaned with its halo, soft rim included.
        import speed
        from types import SimpleNamespace
        page, mask, _, ink = self.haloed_lines(["SO I", "GUESS WE", "WALK HOME", "TONIGHT."], marked=(1, 3), ground=10)
        x0, y0, x1, y1 = ink[0]
        page[y0 - 40:y0 - 20, x0:x0 + 15] = 255  # a light patch of the drawing, two lines up,
        page[y0 - 35:y0 - 25, x0 + 4:x0 + 11] = 0  # with a dark mark in it
        letters = page == 0
        halo = (page == 255) & (cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        page = cv2.GaussianBlur(page, (3, 3), 0)  # the soft edges of a scan
        quads = [[[a - 1, b - 1], [c + 1, b - 1], [c + 1, d + 1], [a - 1, d + 1]] for a, b, c, d in ink]
        region = SimpleNamespace(lines=np.array(quads, np.float32), font_size=y1 - y0,
                                 xyxy=(min(b[0] for b in ink), min(b[1] for b in ink), max(b[2] for b in ink),
                                       max(b[3] for b in ink)),
                                 mangalate_background={"kind": "tracos", "fala": True, "sobre_arte": True})
        image = np.dstack([page] * 3)
        area = speed.paint_halos(image, cv2.dilate(mask, np.ones((21, 21), np.uint8)), [region], mask)[1] > 0
        for a, b, c, d in ink:
            self.assertGreater(area[b:d, a:c][letters[b:d, a:c]].mean(), 0.98)
            self.assertGreater(area[b - 3:d + 3, a - 3:c + 3][halo[b - 3:d + 3, a - 3:c + 3]].mean(), 0.98)
        self.assertFalse(area[y0 - 40:y0 - 20, x0:x0 + 15].any())  # the drawing away from the lines stays

    def test_haloed_lines_are_read_with_the_drawing_around_them_white(self):
        # Manga teste p11: the OCR read the streaks next to the halo as strokes ("GET USED TO
        # THIS" read "TIUSE ITOITHI").  On the copy for the OCR only the letters stay around the lines.
        page, mask, boxes, ink = self.haloed_lines(["SO I", "GUESS WE", "WALK HOME", "TONIGHT."], marked=(0, 4))
        self.assertEqual(quality.haloed_lines(page, boxes), [0, 1, 2, 3])
        rgb = np.dstack([page] * 3)
        white = quality.halo_reading(rgb, boxes)[:, :, 0]
        letters = page == 0
        self.assertTrue((white[letters] == 0).all())  # every letter kept
        x0, y0, x1, y1 = boxes[1]
        around = np.zeros_like(letters)
        around[y0 - 4:y1 + 4, x0 - 4:x1 + 4] = True
        # The drawing next to them is white (bits of ground between letters, closed by their halos, may stay).
        self.assertGreater(np.mean(white[around & ~letters] == 255), 0.95)
        self.assertTrue((white[:20] == page[:20]).all())  # and the page away from them as it was

    def test_lines_in_a_balloon_or_without_halo_are_not_read_again(self):
        gray, mask, ink = self.lettered(["SO I", "GUESS WE", "WALK HOME"], step=28)
        self.assertEqual(quality.haloed_lines(gray, ink), [])
        page, mask, boxes, ink = self.haloed_lines(["SO I", "GUESS WE", "WALK HOME", "TONIGHT."], halo=False)
        self.assertEqual(quality.haloed_lines(page, boxes), [])

    def test_edge_lines_are_rebuilt_in_both_modes(self):
        # Manga teste p4: "IF I WIN, ... IN DEBT." over the drawing is read whole and translated
        # preserving the art too (a held speech kept its widened lines, and the stroke one of them
        # touched was kept whole, leaving a letter of the speech beside it on the page).
        gray, mask, ink = self.lettered(["IF I WIN,", "I'LL GET ONE", "MILLION YEN", "IN DEBT."], step=28)
        first, last = ink[0], ink[3]
        mask[:first[3] - 6, :] = 0
        mask[last[1] + 9:, :] = 0
        lines = [self.Quad(quad(x0 - 1, y0 - 1, x1 + 1, y1 + 1), "", 0.9) for x0, y0, x1, y1 in ink[1:3]]
        image = np.dstack([gray] * 3)
        from unittest import mock
        # Over the drawing there is no flat interior whose letters would complete the mask.
        with mock.patch("quality.bubble_glyphs", lambda image, box, *a, **k: np.zeros(image.shape[:2], bool)):
            self.assertEqual(len(self.run_hook(mask, lines, image)), 4)
            self.assertEqual(len(self.run_hook(mask, lines, image, mode="traduzir")), 4)

    def test_square_vertical_box_of_short_lines_is_split(self):
        # Grand Blue 106 p22: "CON- / DOMS / ?!" in a narrow bubble came as one box a little
        # taller than wide, called vertical; it never reached the line repair and was misread.
        mask = np.zeros((320, 300), np.uint8)
        lines = [self.Quad(quad(20, 20, 280, 40), "", 0.9), self.Quad(quad(20, 280, 280, 300), "", 0.9)]
        rows = []
        for i, text in enumerate(["CON-", "DOMS", "?!"]):
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            x, y = 150 - w // 2, 120 + i * 34
            cv2.putText(mask, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
            rows.append((x, y - h, x + w, y))
        x0, x1 = min(r[0] for r in rows) - 2, max(r[2] for r in rows) + 2
        box = self.Quad(quad(x0, rows[0][1] - 4, x1, rows[-1][3] + 4), "", 0.9, "v")
        result = self.run_hook(mask, lines + [box])
        self.assertNotIn(box, result)
        self.assertEqual(len(result), 5)
        # A column of single letters (a vertical sound effect) comes back as it was.
        column = np.zeros((320, 300), np.uint8)
        for i, letter in enumerate("BOOM"):
            cv2.putText(column, letter, (140, 90 + i * 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3)
        sound = self.Quad(quad(130, 55, 185, 255), "", 0.9, "v")
        result = self.run_hook(column, lines + [sound])
        self.assertIn(sound, result)

    def test_square_vertical_box_never_takes_the_lines_of_its_neighbour(self):
        # One Piece 1161 p4: a "vertical" box over "...TO / FIND" beside a box over "FIND / US A /
        # BOAT!".  Checked together, it hid "FIND" from its neighbour's split and the speech came
        # out as "US A BOAT!".  When it does not split, the lines around it are the same as without it.
        mask = np.zeros((360, 300), np.uint8)
        lines = [self.Quad(quad(20, 20, 280, 40), "", 0.9), self.Quad(quad(20, 320, 280, 340), "", 0.9)]
        rows = []
        for i, text in enumerate(["...TO", "FIND", "US A", "BOAT!"]):
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            x, y = 150 - w // 2, 120 + i * 30
            cv2.putText(mask, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
            rows.append((x, y - h, x + w, y))
        x0, x1 = min(r[0] for r in rows) - 6, max(r[2] for r in rows) + 6
        below = self.Quad(quad(x0, rows[1][1] + 5, x1, rows[3][3] + 4), "", 0.9)
        above = self.Quad(quad(x0 + 4, rows[0][1] - 6, x1 - 4, rows[1][3] + 6), "", 0.9, "v")
        def boxes(result):
            return sorted(tuple(int(v) for v in np.asarray(q.pts).min(axis=0)) + tuple(int(v) for v in np.asarray(q.pts).max(axis=0))
                          for q in result if q is not above)
        without = boxes(self.run_hook(mask, lines + [below]))
        self.assertEqual(boxes(self.run_hook(mask, lines + [below, above])), without)


class LostLineTest(unittest.TestCase):
    """Lines of a speech that fell out of its region (triagem op1161, group 2)."""

    def test_dropped_box_over_the_line_above_is_trimmed_and_read_again(self):
        # One Piece 1161 p8: the box of "HIM?!" also covered the bottom of "TO FIGHT" and a vein.
        kept = [(77, 576, 135, 596), (66, 598, 147, 617), (67, 615, 145, 643)]
        lost = (47, 632, 135, 669)
        self.assertEqual(quality.near_lines([lost], kept), [])                    # too tall as it was
        trimmed = quality.trim_lost(lost, kept)
        self.assertEqual(trimmed, (47, 643, 135, 669))
        self.assertEqual(quality.near_lines([trimmed], kept), [0])
        # A line beside the paragraph, not under it, keeps its box.
        self.assertEqual(quality.trim_lost((300, 600, 380, 640), kept), (300, 600, 380, 640))

    def test_two_boxes_of_the_same_line_become_one(self):
        # One Piece 1161 p4: a small box inside a large one both fit "PIRATES": read twice.
        mask = np.zeros((300, 400), np.uint8)
        cv2.putText(mask, "PIRATES", (120, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        (w, h), _ = cv2.getTextSize("PIRATES", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        lines = [(20, 20, 380, 44), (20, 240, 380, 264)]
        full, inner = (118, 120 - h - 3, 122 + w, 124), (180, 120 - h, 230, 122)
        repaired, _ = repair_lines(mask, lines + [full, inner])
        boxes = [b for b, _ in repaired if b[1] > 60 and b[3] < 200]
        self.assertEqual(len(boxes), 1, repaired)
        # Two different lines close together stay two.
        cv2.putText(mask, "AHOY", (150, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        (w2, h2), _ = cv2.getTextSize("AHOY", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        repaired, _ = repair_lines(mask, lines + [full, (148, 160 - h2 - 3, 152 + w2, 164)])
        self.assertEqual(len([b for b, _ in repaired if b[1] > 60 and b[3] < 200]), 2)

    def test_two_boxes_of_the_same_line_keep_the_whole_line(self):
        # Grand Blue 102 p4: the box kept was the shorter one, and the title came out as "Mayuts".
        mask = np.zeros((300, 400), np.uint8)
        cv2.putText(mask, "CHURCH", (100, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        (w, h), _ = cv2.getTextSize("CHURCH", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        lines = [(20, 20, 380, 44), (20, 240, 380, 264)]
        short, full = (100, 120 - h - 2, 100 + w - 12, 123), (98, 120 - h - 3, 102 + w, 124)
        for order in ([short, full], [full, short]):
            repaired, changes = repair_lines(mask, lines + order)
            # Every change lists its boxes after the repair (the diagnostics draw each one).
            self.assertTrue(all(len(b) == 4 for _, _, after in changes for b in after), changes)
            boxes = [b for b, _ in repaired if 60 < b[1] < 200]
            self.assertEqual(len(boxes), 1, repaired)
            self.assertGreaterEqual(boxes[0][2], 100 + w - 2, boxes)      # the end of the word is in

    def test_a_line_boxed_again_with_its_glow_is_one_line(self):
        # Corpus round (system windows with glowing letters): a second box of the line, wider and
        # a third taller for the glow under the letters, overlapped the first less than SAME_BOX,
        # and every line of the window was read twice ("CLOSE CALL. CLOSE CALL,").
        mask = np.zeros((300, 400), np.uint8)
        cv2.putText(mask, "CLOSE CALL", (100, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
        (w, h), _ = cv2.getTextSize("CLOSE CALL", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        mask[124:131, 96:104 + w] = 255                                   # the glow under the letters
        lines = [(20, 20, 380, 44), (20, 240, 380, 264)]
        tight, glow = (100, 120 - h - 2, 100 + w, 123), (94, 120 - h - 4, 106 + w, 132)
        for order in ([tight, glow], [glow, tight]):
            repaired, _ = repair_lines(mask, lines + order)
            boxes = [b for b, _ in repaired if 60 < b[1] < 200]
            self.assertEqual(len(boxes), 1, repaired)
            self.assertLessEqual(boxes[0][0], 100, boxes)                 # the whole line is in
            self.assertGreaterEqual(boxes[0][2], 100 + w, boxes)

    def test_a_word_boxed_again_inside_its_line_is_one_line(self):
        # Corpus round: the box of the last word lay inside the box of its whole line, a little
        # lower, and the word was read twice.
        self.assertTrue(quality._same_box((100, 100, 244, 123), (182, 107, 238, 124)))
        # Two words side by side on a row are not one inside the other.
        self.assertFalse(quality._same_box((100, 100, 174, 123), (182, 100, 243, 123)))

    def test_two_lines_of_a_slanted_note_stay_two(self):
        # The neighbour: two lines of a hand-lettered note, the second lower down a slant, share
        # most of the shorter one's rows (0.81) and are still two lines: the shorter lies 0.79
        # inside the other, which it covers only 0.39 of.
        self.assertFalse(quality._same_box((100, 110, 220, 180), (98, 100, 174, 154)))

    def test_the_lines_of_a_tilted_paragraph_stay_apart(self):
        # The neighbour, found in review: the upright boxes of the lines of a paragraph written at
        # a slant lie over each other as much as a line and its glow, and the three became one box
        # (one line read, two lost).  Tilted lines are weighed by their tilted quads.
        for angle, width, size in ((15, 400, 0.7), (20, 400, 0.7), (25, 250, 0.7), (30, 250, 1.0)):
            mask = np.zeros((700, 700), np.uint8)
            boxes, quads = [], {}
            turn = cv2.getRotationMatrix2D((150, 300), angle, 1.0)
            for k in range(3):
                layer = np.zeros_like(mask)
                base = 300 + k * round(29 * size)
                cv2.putText(layer, "MMMMMMMMMMMMMMMMMMMM", (150, base), cv2.FONT_HERSHEY_SIMPLEX, size, 255, 2)
                layer[:, 150 + width:] = 0
                layer = cv2.warpAffine(layer, turn, (700, 700), flags=cv2.INTER_NEAREST)
                ys, xs = np.nonzero(layer)
                boxes.append((int(xs.min()) - 1, int(ys.min()) - 1, int(xs.max()) + 2, int(ys.max()) + 2))
                top = base - round(22 * size) - 2
                corners = np.array([[148, top, 1], [152 + width, top, 1], [152 + width, base + 3, 1], [148, base + 3, 1]])
                quads[k] = (corners @ turn.T).tolist()
                mask |= layer
            with self.subTest(angle=angle):
                repaired, changes = repair_lines(mask, boxes, tilted=quads)
                self.assertFalse([c for c in changes if c[0] == "same"], changes)
                self.assertGreaterEqual(len(repaired), 3, repaired)

    def test_the_pieces_of_one_tilted_box_are_weighed_as_boxes(self):
        # Corpus round: a slanted sound effect boxed by one tilted quad was cut in two pieces; both
        # took the quad, were one line, and the level union went to the drawing, left in English.
        quad = [(156, 100), (219, 125), (210, 148), (146, 123)]
        pieces = [((153, 106, 193, 135), 0), ((177, 118, 219, 147), 0)]
        self.assertEqual(quality._join_same_lines(pieces, {0: quad}, []), pieces)
        # A level box over the same word from another detector is weighed by the quad: one word.
        joined = quality._join_same_lines([((146, 100, 219, 148), 0), ((150, 104, 214, 143), 1)], {0: quad}, [])
        self.assertEqual(len(joined), 1)

    def test_a_tilted_word_boxed_again_is_one_word(self):
        # The other side: a short word whose detector quad came out tilted, boxed again level a
        # little lower by the second detector, is still one word read once.
        mask = np.zeros((300, 400), np.uint8)
        cv2.putText(mask, "WERE", (150, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)
        lines = [(20, 20, 380, 44), (20, 240, 380, 264)]
        quad = [(157, 98), (211, 104), (209, 123), (155, 117)]                # tilted about 6 degrees
        repaired, _ = repair_lines(mask, lines + [(155, 98, 211, 123), (150, 104, 206, 121)], tilted={2: quad})
        self.assertEqual(len([b for b, _ in repaired if 60 < b[1] < 200]), 1, repaired)

    def test_punctuation_beside_the_word_on_its_row_is_its_end(self):
        # "WHAT" and "?!" in two boxes on one row: the engine used to join them.
        self.assertEqual(quality.punctuation_owners([(100, 50, 160, 70), (164, 50, 180, 70)], ["WHAT", "?!"]), {1: 0})
        # Far along the row it is not.
        self.assertEqual(quality.punctuation_owners([(100, 50, 160, 70), (260, 50, 276, 70)], ["WHAT", "?!"]), {})
        # Right before a word on its row, it is not that word's end.
        self.assertEqual(quality.punctuation_owners([(100, 50, 160, 70), (82, 50, 96, 70)], ["WHAT", "!!"]), {})

    def test_one_glyph_marks_are_plain_punctuation_before_translation(self):
        from types import SimpleNamespace
        from engine_compat import fix_ocr
        regions = [SimpleNamespace(text="DAD ⁈"), SimpleNamespace(text="WAIT‼ WHAT⁉ HUH⁇")]
        fix_ocr(regions)
        self.assertEqual([r.text for r in regions], ["DAD ?!", "WAIT!! WHAT!? HUH??"])

    def test_punctuation_line_ends_the_speech_above_it(self):
        # One Piece 1161 p5: "URGH" over a taller "...!!": dropped as text with no letters.
        boxes = [(322, 464, 385, 492), (323, 484, 384, 527), (500, 100, 600, 130)]
        texts = ["URGH", "...!", "HELLO"]
        self.assertEqual(quality.punctuation_owners(boxes, texts), {1: 0})
        # Punctuation far from any speech, or a line with letters, joins nothing.
        self.assertEqual(quality.punctuation_owners([(10, 10, 60, 40), (300, 600, 350, 640)], ["HEY", "!!"]), {})
        self.assertEqual(quality.punctuation_owners(boxes[:1] + [(323, 494, 384, 520)], ["URGH", "OH!"]), {})
        # "WHAT" over a lone "⁈" (One Piece 1161 p7) is punctuation too.
        self.assertEqual(quality.punctuation_owners([(612, 31, 662, 50), (628, 55, 646, 73)], ["WHAT", "⁈"]), {1: 0})


    def test_punctuation_joins_only_a_kept_speech_after_the_art_decision(self):
        from functools import cached_property
        from types import SimpleNamespace
        from engine_compat import end_punctuation, set_aside_punctuation

        class Block:
            def __init__(self, box, text):
                x0, y0, x1, y1 = box
                self.lines = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], np.int32)
                self.text, self.texts = text, [text]

            @cached_property
            def xyxy(self):
                return np.array([self.lines[..., 0].min(), self.lines[..., 1].min(),
                                 self.lines[..., 0].max(), self.lines[..., 1].max()])

        def line(box, text):
            x0, y0, x1, y1 = box
            return SimpleNamespace(pts=np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), text=text, direction="h")
        word, dots = line((322, 464, 385, 492), "URGH"), line((323, 484, 384, 527), "...!")
        ctx = SimpleNamespace(textlines=[word, dots])
        set_aside_punctuation(ctx)
        self.assertEqual(ctx.textlines, [word])                    # the engine never sees the dots
        speech = Block((322, 464, 385, 492), "URGH")
        speech.xyxy
        end_punctuation(ctx, [speech])
        self.assertEqual(speech.text, "URGH ...!")
        self.assertEqual(len(speech.lines), 2)                     # one box per line
        self.assertEqual(int(speech.xyxy[3]), 527)                 # the cached box was refreshed
        # With no kept speech near it (the word went to the art), nothing is joined.
        ctx = SimpleNamespace(textlines=[word, dots])
        set_aside_punctuation(ctx)
        far = Block((600, 100, 700, 130), "HELLO")
        end_punctuation(ctx, [far])
        self.assertEqual(far.text, "HELLO")
        # Its owner went to the art (a sound effect): the line is not given to the next speech.
        ctx = SimpleNamespace(textlines=[word, dots])
        set_aside_punctuation(ctx)
        sound, other = Block((322, 464, 385, 492), "URGH"), Block((320, 532, 390, 552), "HEY THERE")
        ctx.mangalate_preserved = [sound]
        end_punctuation(ctx, [other])
        self.assertEqual(other.text, "HEY THERE")
        # A "!!!" well below the last line of a long speech (One Piece 1161 p16, the end of a sound
        # effect) is measured from that line, not from the whole block: nothing is joined.
        long = Block((80, 740, 230, 760), "NOW TAKE")
        long.lines = np.concatenate([long.lines] + [long.lines + [0, 24 * k] for k in range(1, 4)])
        long.__dict__.pop("xyxy", None)
        ctx = SimpleNamespace(textlines=[line((83, 912, 135, 949), "!!!")])
        set_aside_punctuation(ctx)
        end_punctuation(ctx, [long])
        self.assertEqual(long.text, "NOW TAKE")


class OcrAlternativesTest(unittest.TestCase):
    """The 48px OCR's alternative readings of a line (engine_compat.better_reading).

    Corpus round (pb-limpo p5): a word read with one letter off ("IROM" for "IRON") was
    translated as a name; the OCR's own beam search had the right word as its second reading.
    """

    def test_words_the_list_does_not_know(self):
        from quality import unknown_words
        self.assertEqual(unknown_words("THE DOOR IS MADE OF IROM!"), ["IROM"])
        self.assertEqual(unknown_words("I'M 3RD... 500 YEN, 108CM, 20%! DON'T GO, A- O (HEY)"), [])
        self.assertEqual(unknown_words("J0B... SHE'S PUTON"), ["J0B", "PUTON"])
        self.assertEqual(unknown_words("VELMORA'S ANNA"), ["VELMORA'S"])   # a name the list lacks
        self.assertEqual(unknown_words("ANYWAY(,"), ["ANYWAY("])          # a letter read as a bracket

    def test_takes_the_reading_with_fewer_unknown_words_within_the_margin(self):
        from engine_compat import better_reading, OCR_CHOICE_MARGIN
        found = [("THE DOOR IS MADE OF IROM!", [], -0.4), ("THE DOOR IS MADE OF IRON!", [], -1.1)]
        self.assertEqual(better_reading(found[0][0], found), 1)
        unlikely = [found[0], (found[1][0], [], -0.4 - OCR_CHOICE_MARGIN - 0.1)]
        self.assertIsNone(better_reading(found[0][0], unlikely))

    def test_a_name_every_reading_shares_stays(self):
        from engine_compat import better_reading
        names = [("VELMORA TOKANE", [], -0.2), ("VELMORA TOKANE.", [], -0.9), ("VELMORA TOKAN3", [], -1.5)]
        self.assertIsNone(better_reading("VELMORA TOKANE", names))
        # ...while another word of the same line is fixed.
        line = [("VELMORA'S DISCIPLNE", [], -0.3), ("VELMORA'S DISCIPLINE", [], -0.8)]
        self.assertEqual(better_reading(line[0][0], line), 1)

    def test_a_reading_of_known_words_is_kept(self):
        from engine_compat import better_reading
        self.assertIsNone(better_reading("WHAT KIND", [("WHAT KING", [], -0.1), ("WHAT KIND", [], -0.3)]))
        self.assertIsNone(better_reading("FIME", []))

    def test_numbers_and_lone_letters_count_neither_way(self):
        from engine_compat import better_reading
        # A sound effect read as a number, or a stray mark read as "I", is no better a reading.
        self.assertIsNone(better_reading("GK", [("GK", [], -0.1), ("6K", [], -1.0)]))
        self.assertIsNone(better_reading("BWAH-", [("BWAH-", [], -0.1), ("BWAH I", [], -1.0)]))
        self.assertIsNone(better_reading("ANYWAYS,", [("ANYWAYS,", [], -0.1), ("ANYWAY(,", [], -0.9)]))
        # A word still wins beside them.
        found = [("ROOM 2O1, I THIMK", [], -0.2), ("ROOM 2O1, I THINK", [], -0.7)]
        self.assertEqual(better_reading(found[0][0], found), 1)

    def test_a_short_reading_stays(self):
        from engine_compat import better_reading
        # A stroke of the drawing read as one or two marks could come back a word.
        self.assertIsNone(better_reading("m", [("m", [], -0.1), ("IT", [], -1.0)]))
        self.assertIsNone(better_reading("/T", [("/T", [], -0.1), ("IT", [], -1.0)]))
        self.assertEqual(better_reading("BU7", [("BU7", [], -0.1), ("BUT", [], -1.0)]), 1)

    def test_only_the_first_reading_of_the_lines_chooses(self):
        import contextlib
        import types
        from unittest import mock
        import engine_compat

        class Batch(list):
            device = "cpu"
        fake_torch = types.ModuleType("torch")
        fake_torch.no_grad = contextlib.nullcontext
        fake_torch.tensor = lambda data, device=None: list(data)
        model = types.SimpleNamespace(dictionary=["<PAD>", "<S>", "</S>", "<SP>", "F", "I", "M", "E", "N"])
        engine = [([4, 5, 6, 7, 2], 0.9, "fg", "bg", "fi", "bi")]          # "FIME"
        calls = []

        def alternatives(model, img, width, start_tok, end_tok, max_len):
            calls.append(width)
            return None, None, [("FIME", [4, 5, 6, 7, 2], -0.1), ("FINE", [4, 5, 8, 7, 2], -0.6)]
        wrapped = engine_compat.choose_readings(lambda *args: list(engine))
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                mock.patch.object(engine_compat, "ocr_alternatives", alternatives), \
                mock.patch.object(engine_compat, "_reading_colours", lambda *args: ("f", "b", "fi", "bi")):
            self.assertEqual(wrapped(model, Batch([None]), [10]), engine)   # read again: as the engine read it
            self.assertEqual(calls, [])
            token = engine_compat._OCR_CHOOSING.set(True)
            try:
                (ids, prob, *_colours), = wrapped(model, Batch([None]), [10])
            finally:
                engine_compat._OCR_CHOOSING.reset(token)
        self.assertEqual(([int(v) for v in ids], prob), ([4, 5, 8, 7, 2], 0.9))  # "FINE", the engine's confidence

    def test_a_word_broken_across_lines_is_not_completed(self):
        from engine_compat import better_reading
        from quality import unknown_words
        # "HORRI-" goes on in the next line ("-BLE"): no list knows the piece, and a short word
        # put in its place would turn into another word (or a name) in the translation.
        self.assertEqual(unknown_words("IT WAS HORRI- -BLE?"), [])
        self.assertIsNone(better_reading("IT WAS HORRI-", [("IT WAS HORRI-", [], -0.2), ("IT WAS HORRID", [], -2.6)]))
        # Beside another word that is fixed, the piece stays as read.
        found = [("TIIE DOOR WAS HORRI-", [], -0.2), ("THE DOOR WAS HORRID", [], -0.6), ("THE DOOR WAS HORRI-", [], -1.0)]
        self.assertEqual(better_reading(found[0][0], found), 2)

    def test_how_a_character_speaks_stays(self):
        from engine_compat import better_reading
        from quality import ocr_words, unknown_words
        # A stutter, a stretched shout and an honorific are no list's words, and the nearest word
        # of the list would lose them ("B-BUT" -> "BUT", "NOOOO" -> "NO", "SENPAI" -> "SEN PAI").
        self.assertEqual(unknown_words("B-BUT WH-WHAT... NOOOO! HYUNG, SENPAI, KAI-KUN"), [])
        self.assertIsNone(better_reading("NOOOO!", [("NOOOO!", [], -0.1), ("NO!", [], -1.0)]))
        found = [("B-BUT SENPAI, TIIS", [], -0.2), ("BUT SEN PAI, THIS", [], -0.6), ("B-BUT SENPAI, THIS", [], -0.9)]
        self.assertEqual(better_reading(found[0][0], found), 2)
        self.assertIsNone(better_reading(found[0][0], found[:2]))
        # A word of the list said twice is still a word, and three I's or L's are as often strokes.
        self.assertEqual(ocr_words("BYE-BYE"), [("BYE-BYE", True)])
        self.assertEqual(unknown_words("TIIIS"), ["TIIIS"])

    def test_numbers_stay_as_read(self):
        from engine_compat import better_reading
        # A number of two or more figures counts neither way, so the choice never changes it:
        # "21" -> "2" would change the number in the translation.
        found = [("ROOM 21 IS FIME", [], -0.2), ("ROOM 2 IS FINE", [], -0.6), ("ROOM 21 IS FINE", [], -1.0)]
        self.assertEqual(better_reading(found[0][0], found), 2)
        # A lone figure is as often a letter ("1" for "I").
        found = [("1 THIMK SO", [], -0.2), ("I THINK SO", [], -0.9)]
        self.assertEqual(better_reading(found[0][0], found), 1)

    def test_a_line_in_capitals_takes_no_small_letter(self):
        from engine_compat import better_reading
        # An "l" for an "I" is the OCR mistaking a shape: the capitals of the speech stay.
        self.assertIsNone(better_reading("FAII", [("FAII", [], -0.1), ("FAIl", [], -2.8), ("fail", [], -4.3)]))
        # A line already read with small letters may take one.
        self.assertEqual(better_reading("WELL, fiME", [("WELL, fiME", [], -1.2), ("WELL, finE", [], -1.7)]), 1)

    def test_the_likelier_of_equally_good_readings_wins(self):
        from engine_compat import better_reading
        found = [("FIME AND IROM", [], -0.1), ("FINE AND IROM", [], -0.5), ("FIME AND IRON", [], -0.6),
                 ("FINE AND IRON", [], -0.9)]
        self.assertEqual(better_reading(found[0][0], found), 3)
        self.assertEqual(better_reading(found[0][0], found[:3]), 1)

    def test_known_readings_leave_the_engine_search_untouched(self):
        from types import SimpleNamespace
        from engine_compat import choose_readings
        engine = [([4, 5, 2], 0.9, "fg", "bg", "fi", "bi")]
        wrapped = choose_readings(lambda *args: list(engine))
        model = SimpleNamespace(dictionary=["<PAD>", "<S>", "</S>", "<SP>", "H", "I"])
        self.assertEqual(wrapped(model, None, [10]), engine)


class OcrRescueTest(unittest.TestCase):
    """A line dropped by the OCR threshold inside a paragraph is read again (TBATE 236 p6)."""

    class Line:
        def __init__(self, box, text=""):
            self.pts, self.text, self.prob, self.direction = np.asarray(quad(*box)), text, 0.0, "h"

    def run_ocr(self, lines, dropped, reading="MUSTVE MAL-"):
        import asyncio
        import types
        from types import SimpleNamespace
        from engine_compat import rescue_ocr, RESCUE_PROB
        seen = {}
        async def dispatch(name, image, textlines, config, device, verbose):
            import engine_compat
            seen["prob"], seen["count"] = config.prob, len(textlines)
            seen["choosing"] = engine_compat._OCR_CHOOSING.get()
            for line in textlines:
                line.text, line.prob = reading(line) if callable(reading) else reading, 0.08
            return list(textlines)
        module = types.ModuleType("manga_translator.ocr")
        module.dispatch = dispatch
        async def original(self, config, ctx):
            for line in ctx.textlines:
                line.text = "" if line in dropped else "OK TEXT"
            return [line for line in ctx.textlines if line not in dropped]
        ocr_config = SimpleNamespace(ocr="48px", prob=None, model_copy=lambda deep: SimpleNamespace(ocr="48px", prob=None))
        config = SimpleNamespace(ocr=ocr_config, render=SimpleNamespace(font_color_fg=None, font_color_bg=None))
        ctx = SimpleNamespace(textlines=lines, img_rgb=None)
        translator = SimpleNamespace(device="cpu", verbose=False)
        saved = sys.modules.get("manga_translator.ocr")
        sys.modules["manga_translator.ocr"] = module
        try:
            result = asyncio.run(rescue_ocr(original)(translator, config, ctx))
        finally:
            if saved is None:
                sys.modules.pop("manga_translator.ocr", None)
            else:
                sys.modules["manga_translator.ocr"] = saved
        self.assertTrue(not seen or seen["prob"] == RESCUE_PROB)
        return result, seen, ctx

    def test_dropped_line_between_kept_lines_is_read_again(self):
        lines = [self.Line((100, 40 + i * 34, 300, 68 + i * 34)) for i in range(4)]
        result, seen, ctx = self.run_ocr(lines, [lines[2]])
        self.assertEqual(seen["count"], 1)
        self.assertEqual(len(result), 4)
        self.assertEqual(len(ctx.mangalate_ocr_rescued), 1)

    def test_a_dropped_line_read_again_chooses_its_reading(self):
        # Corpus round: a doubtful line ("fiME") passed the threshold in one batch and the reading
        # was chosen ("finE"); in another batch it was dropped, read again here and kept "fiME".
        # Read again, it is still the line's first reading and chooses like one.
        import engine_compat
        lines = [self.Line((100, 40 + i * 34, 300, 68 + i * 34)) for i in range(4)]
        _, seen, _ = self.run_ocr(lines, [lines[2]])
        self.assertTrue(seen["choosing"])
        self.assertFalse(engine_compat._OCR_CHOOSING.get())           # and only while it is read

    def test_drawn_symbol_read_as_one_letter_repeated_is_not_rescued(self):
        # One Piece 1161 p16: an anger vein and a broken heart under the last line of a
        # bubble were read again as "JJJJ", erased, and "Jjjj" was written at the end of the speech.
        lines = [self.Line((100, 40 + i * 34, 300, 68 + i * 34)) for i in range(4)]
        result, seen, ctx = self.run_ocr(lines, [lines[3]], reading="JJJJ")
        self.assertEqual(seen["count"], 1)
        self.assertEqual(len(result), 3)
        self.assertEqual(ctx.mangalate_ocr_rescued, [])
        self.assertEqual(ctx.mangalate_drawn, [[100, 142, 300, 170]])  # left out of the cleaning mask
        # A drawn-out cry still has two letters: it is speech and is read again.
        result, _, ctx = self.run_ocr(lines, [lines[3]], reading="WAAAH!!")
        self.assertEqual(len(result), 4)
        self.assertEqual(ctx.mangalate_drawn, [])
        # So is one vowel drawn out, the end of a cry split in two lines ("GYAA- / AAA!!!").
        result, _, ctx = self.run_ocr(lines, [lines[3]], reading="AAA!!!")
        self.assertEqual(len(result), 4)
        self.assertEqual(ctx.mangalate_drawn, [])

    def test_lonely_dropped_line_is_left_alone(self):
        # Read again, it is no English text: a drawing or a mark the detector took for a line.
        lines = [self.Line((100, 40, 300, 68)), self.Line((100, 600, 300, 628))]
        for reading in ("MUSTVE MAL-", "GAAA", "XKQT ZZV", "OK"):
            result, _, ctx = self.run_ocr(lines, [lines[1]], reading=reading)
            self.assertEqual(len(result), 1, reading)
            self.assertFalse(getattr(ctx, "mangalate_ocr_rescued", []), reading)

    def test_lonely_dropped_lines_that_read_as_english_text_are_kept(self):
        # A translator's note in lower-case italics under a panel, far from any speech, read
        # under the OCR's bar: kept when it reads as English text, with the line beside it.
        lines = [self.Line((100, 40, 300, 68)), self.Line((100, 600, 500, 622)), self.Line((100, 626, 460, 648))]
        result, _, ctx = self.run_ocr(lines, lines[1:], reading="*“Kiri” is the old word for mist, and a name for a blade.")
        self.assertEqual(len(result), 3)
        self.assertEqual(len(ctx.mangalate_ocr_rescued), 2)

    def test_a_chain_of_dropped_lines_from_a_kept_line_is_read_as_before(self):
        # Three dropped lines under a kept one, half a line apart: the third is too far from the
        # kept line to be read beside it, but is reached through the second, and the last one
        # ("WORLD.") through the third.  Taken first as lines alone, the third read as English and
        # the last, held to that, stayed unread and kept the whole caption in English.
        lines = [self.Line((100, 40 + i * 42, 300, 68 + i * 42)) for i in range(4)]
        reading = lambda line: "WORLD." if line is lines[3] else "the old word for mist and blade"
        result, _, ctx = self.run_ocr(lines, lines[1:], reading=reading)
        self.assertEqual(len(result), 4)
        self.assertEqual(len(ctx.mangalate_ocr_rescued), 3)
        self.assertEqual(ctx.mangalate_unread, [])

    def test_a_line_beside_only_a_lonely_english_line_must_read_as_english_too(self):
        # The handle over a post ("@AAAXX" read "GAAA") beside its text: kept through the text
        # line, it went to the AI as a word.  It stays out, unread.
        lines = [self.Line((100, 40, 300, 68)), self.Line((100, 600, 160, 616)), self.Line((100, 620, 500, 642))]
        note = "*“Kiri” is the old word for mist, and a name for a blade."
        result, _, ctx = self.run_ocr(lines, lines[1:], reading=lambda line: "GAAA" if line is lines[1] else note)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(ctx.mangalate_ocr_rescued), 1)
        self.assertEqual([list(b) for b in ctx.mangalate_unread], [[100, 600, 160, 616]])

    def test_english_line(self):
        from quality_words import english_line
        self.assertTrue(english_line("*“Kiri”is the old word for mist, and a name for,a blade"))
        self.assertTrue(english_line("“Kiri”means“mist,”the old word"))          # quotes glued between words
        self.assertTrue(english_line("I'm thinking of the 2nd year or the lst one."))
        for text in ("", "GAAA", "DTHEDDJ", "CH", "ン", "HAVE", "MDDLE", "BVT YOVR FAVOVRITE KoToBVKI ABOVT",
                     "the old XKQT ZZVR BRRT", "IN IN IN", "AN IN ON", "III III III", "ON ON ON ON"):
            self.assertFalse(english_line(text), text)

    def test_last_two_dropped_lines_are_both_read_again(self):
        # Webtoon in a narrow condensed font: the last two lines of a caption were dropped; the
        # second was read again beside the first, and the last one, beside only a dropped line,
        # stayed in English under the translation.
        lines = [self.Line((100, 40 + i * 42, 300, 68 + i * 42)) for i in range(3)]  # gaps of half a line
        result, seen, ctx = self.run_ocr(lines, lines[1:])
        self.assertEqual(len(result), 3)
        self.assertEqual(len(ctx.mangalate_ocr_rescued), 2)

    def test_line_beside_a_dropped_line_that_stays_dropped_is_left_alone(self):
        # The line read again is a drawing ("JJJJ"): the one beside it is not read through it.
        lines = [self.Line((100, 40 + i * 42, 300, 68 + i * 42)) for i in range(3)]  # gaps of half a line
        result, seen, ctx = self.run_ocr(lines, lines[1:], reading="JJJJ")
        self.assertEqual((seen["count"], len(result)), (1, 1))

    def read_haloed(self, page, boxes):
        """The OCR hook over a real page: the OCR reads "ON WHITE" surely where the drawing
        around the lines was painted white, and the page reading drops the third line."""
        import asyncio
        import types
        from types import SimpleNamespace
        from engine_compat import rescue_ocr
        lines = [self.Line(b) for b in boxes]
        x0, y0, x1, y1 = boxes[0]
        async def dispatch(name, image, textlines, config, device, verbose):
            on_white = image[(y0 + y1) // 2, x0 - 7, 0] == 255
            for line in textlines:
                line.text, line.prob = ("ON WHITE", 0.6) if on_white else ("PAGE", 0.05)
            return list(textlines)
        async def original(self, config, ctx):
            kept = []
            for line, reading in zip(ctx.textlines, [("B4D", 0.3), ("GOOD", 0.9), None, ("FINE", 0.8)]):
                if reading:
                    line.text, line.prob = reading
                    kept.append(line)
            return kept
        class Quad:
            def __init__(self, pts, text, prob):
                self.pts, self.text, self.prob, self.direction = np.asarray(pts), text, prob, "h"
        ocr_module, utils_module = types.ModuleType("manga_translator.ocr"), types.ModuleType("manga_translator.utils")
        ocr_module.dispatch, utils_module.Quadrilateral = dispatch, Quad
        ocr_config = SimpleNamespace(ocr="48px", prob=None, model_copy=lambda deep: SimpleNamespace(ocr="48px", prob=None))
        config = SimpleNamespace(ocr=ocr_config, render=SimpleNamespace(font_color_fg=None, font_color_bg=None))
        ctx = SimpleNamespace(textlines=lines, img_rgb=np.dstack([page] * 3))
        saved = {key: sys.modules.get(key) for key in ("manga_translator.ocr", "manga_translator.utils")}
        sys.modules.update({"manga_translator.ocr": ocr_module, "manga_translator.utils": utils_module})
        try:
            result = asyncio.run(rescue_ocr(original)(SimpleNamespace(device="cpu", verbose=False), config, ctx))
        finally:
            for key, value in saved.items():
                if value is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = value
        return lines, result

    def test_haloed_lines_keep_the_surer_reading_made_on_white(self):
        # Manga teste p11: the drawing next to the halo was read as strokes and the speech was
        # translated with the wrong sense.  Each haloed line keeps the surer of its two readings,
        # and one dropped on the page is kept when read on white as surely as the OCR keeps a line.
        page, _, boxes, _ = LineRepairTest.haloed_lines(LineRepairTest(), ["SO I", "GUESS WE", "WALK HOME", "TONIGHT."],
                                                       marked=(0, 4))
        lines, result = self.read_haloed(page, boxes)
        self.assertEqual([line.text for line in lines], ["ON WHITE", "GOOD", "ON WHITE", "FINE"])
        self.assertEqual(len(result), 4)

    def test_lines_in_a_balloon_keep_the_page_reading(self):
        gray, _, ink = LineRepairTest.lettered(LineRepairTest(), ["SO I", "GUESS WE", "WALK HOME", "TONIGHT."], step=28)
        lines, _ = self.read_haloed(gray, [(x0 - 1, y0 - 1, x1 + 1, y1 + 1) for x0, y0, x1, y1 in ink])
        self.assertEqual([line.text for line in lines[:2]], ["B4D", "GOOD"])


class BubbleGlyphTest(unittest.TestCase):
    """Letters the detector mask missed are found as holes in the flat interior (TBATE new p12)."""

    def page(self, double_outline=False):
        image = np.full((400, 500, 3), 60, np.uint8)
        cv2.ellipse(image, (250, 200), (200, 150), 0, 0, 360, (250, 250, 250), -1)
        cv2.ellipse(image, (250, 200), (200, 150), 0, 0, 360, (0, 0, 0), 4)
        if double_outline:
            cv2.ellipse(image, (250, 200), (185, 135), 0, 0, 360, (170, 170, 170), 1)
        for i, text in enumerate(["THIS IS", "GOING TO BE", "OF US."]):
            cv2.putText(image, text, (150, 150 + i * 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
        return image

    def test_letters_below_the_box_are_found(self):
        image = self.page()
        found = bubble_glyphs(image, (145, 120, 360, 200), 30, near=1.6)
        self.assertGreater(found[205:240, 150:300].sum(), 100)   # "OF US." line
        self.assertFalse(found[:, :60].any())                    # nothing outside the bubble

    def test_hairline_of_a_double_outline_is_not_a_letter(self):
        image = self.page(double_outline=True)
        found = bubble_glyphs(image, (145, 120, 360, 240), 30, near=3)
        self.assertFalse(found[60:70, 200:300].any())            # top of the inner hairline

    def test_drawing_read_as_one_letter_repeated_stays_whole(self):
        # One Piece 1161 p16: an anger vein under the last line was read as "JJJJ".  Its own
        # box gives back only the drawing; the letters of the line above are not touched.
        image = self.page()
        vein = np.zeros(image.shape[:2], np.uint8)
        for dx in (0, 14):
            cv2.ellipse(vein, (230 + dx, 252), (6, 10), 0, 90, 270, 255, 3)
            cv2.ellipse(vein, (230 + dx + 28, 252), (6, 10), 0, -90, 90, 255, 3)
        image[vein > 0] = (10, 10, 10)
        keep = quality.drawn_marks(image, [(218, 240, 284, 264)])
        self.assertTrue(keep[vein > 0].all())
        self.assertFalse(keep[200:232, :].any())       # the line "OF US." just above
        self.assertFalse(quality.drawn_marks(image, []).any())

    def test_text_on_art_gives_nothing(self):
        image = noisy_art((500, 400))
        write(image, "CLENCH", (100, 200), (10, 10, 10), 1.4)
        self.assertFalse(bubble_glyphs(image, (95, 160, 300, 210), 40).any())

    def test_missing_line_is_added_when_the_mask_misses_it(self):
        image = self.page()
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[120:200, 145:360] = 255  # detector saw the first two lines only
        boxes = [(145, 122, 290, 158), (145, 162, 360, 198)]
        seen = mask > 0
        for box in boxes:
            seen |= bubble_glyphs(image, box, box[3] - box[1], near=1.6)
        _, changes = repair_lines(seen.astype(np.uint8) * 255, boxes)
        self.assertEqual([kind for kind, _, _ in changes], ["added"])

    def dotted(self):
        # A line ending in "..." whose last dots sit just past the box, and a row of dots under it.
        image = self.page()
        image[100:300, 120:400] = 250
        cv2.putText(image, "THE WORD", (150, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
        dots = [(318, 166), (330, 166), (342, 166), (200, 200), (212, 200), (224, 200)]
        for x, y in dots:
            cv2.circle(image, (x, y), 3, (10, 10, 10), -1)
        return image, (148, 146, 322, 172), dots

    def test_letters_cut_by_the_box_are_cleaned_whole(self):
        # Grand Blue 102 p42/p20: the last dot of "...", or a row of dots under the word,
        # was cleaned only up to the box margin and left a grey half dot.
        image, box, dots = self.dotted()
        clean = glyphs_to_clean(image, box, 26)
        for x, y in dots:
            self.assertTrue(clean[y - 3:y + 4, x - 3:x + 4].all(), (x, y))
        self.assertFalse(clean[:, :60].any())          # the bubble outline stays

    def test_word_past_the_box_is_not_cleaned(self):
        # A word the box left out (printed text running on past what was read) was not
        # translated: erasing it would lose it.  Only the dots of punctuation follow the line.
        image = self.page()
        image[100:300, 120:400] = 250
        cv2.putText(image, "THE", (150, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
        cols = np.flatnonzero((image[140:175, 120:400, 0] < 128).any(axis=0)) + 120
        end = int(cols[-1]) + 1
        cv2.putText(image, "IT", (end + 2, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
        clean = glyphs_to_clean(image, (148, 146, end, 172), 26)
        self.assertFalse(clean[150:172, end + 6:end + 8].all(axis=1).any())  # only the margin touches the "I"
        self.assertFalse(clean[150:172, end + 18:end + 28].any())            # the next letter stays

    def test_small_letters_of_the_line_below_are_not_dots(self):
        # A line in lower case under the box that was not read: its small letters are not punctuation.
        image = self.page()
        image[100:300, 120:400] = 250
        cv2.putText(image, "THE WORD", (150, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
        cv2.putText(image, "one more line", (160, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 10), 2)
        clean = glyphs_to_clean(image, (148, 146, 322, 172), 26)
        self.assertFalse(clean[186:202, 150:330].any())

    def small_dots(self, colour=(10, 10, 10)):
        # One Piece 1161 p4: dots of "..." only 2 px wide, before the first word and on the rows
        # over and under the line ("... / FIELD / ..."), as thin as a hairline.
        image = self.page()
        image[100:300, 120:400] = 250
        cv2.putText(image, "THE WORD", (180, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
        dots = [(156, 166), (164, 166), (172, 166), (230, 132), (238, 132), (246, 132),
                (230, 182), (238, 182), (246, 182)]
        for x, y in dots:
            image[y - 1:y + 1, x - 1:x + 1] = colour
        return image, (178, 146, 330, 172), dots

    def test_thin_dots_around_the_line_are_cleaned(self):
        image, box, dots = self.small_dots()
        clean = glyphs_to_clean(image, box, 26)
        for x, y in dots:
            self.assertTrue(clean[y - 1:y + 1, x - 1:x + 1].all(), (x, y))
        # The line repair does not see them: it stretched a line box to dots and onto the next
        # bubble (Grand Blue 102 p31).
        self.assertFalse(bubble_glyphs(image, box, 26, near=1.6)[130:134, 228:248].any())

    def test_dots_over_a_column_beside_another_are_cleaned(self):
        # One Piece 1161 p4: a caption of columns side by side; the row of dots over the middle
        # column has a letter of the next column at its height, just past the box.  It is another
        # block, far from the dots, not a word on their row: the dots stayed over the translation.
        image, box, dots = self.small_dots()
        cv2.putText(image, "G", (340, 142), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
        clean = glyphs_to_clean(image, box, 26)
        for x, y in dots:
            self.assertTrue(clean[y - 1:y + 1, x - 1:x + 1].all(), (x, y))
        self.assertFalse(clean[118:140, 345:365].any())   # the other column stays

    def test_drops_beside_another_column_are_not_dots(self):
        # Specks of a drawing (drops of unlike size) over the line, with a letter at their height
        # far away: not a row of "...", so the letter still stops them.
        image, box, _ = self.small_dots()
        image[128:136, 225:250] = 250                     # no dots over the line
        cv2.circle(image, (232, 130), 4, (10, 10, 10), -1)
        image[132:134, 246:248] = (10, 10, 10)
        cv2.putText(image, "G", (340, 142), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
        clean = glyphs_to_clean(image, box, 26)
        self.assertFalse(clean[125:136, 226:250].any())

    def test_word_beside_the_dots_still_stops_them(self):
        # A word right beside the row of dots makes it a line that was not read: it stays.
        image, box, dots = self.small_dots()
        cv2.putText(image, "NO", (256, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 10), 2)
        clean = glyphs_to_clean(image, box, 26)
        self.assertFalse(clean[131:133, 229:247].any())

    def test_fragments_of_hatching_are_not_dots(self):
        # Grand Blue 102 p33: short diagonal strokes of hatching beside the bubble text have a
        # square box, dark ink and a size of a few px, like a dot, but are not punctuation.
        image, box, _ = self.small_dots()
        for x in (300, 306):                       # a lone diagonal stroke and its neighbour
            for i in range(5):
                image[188 + i, x + i] = (10, 10, 10)
        cv2.rectangle(image, (318, 188), (319, 189), (10, 10, 10), -1)   # a blob with a stroke beside it
        for i in range(4):
            image[188 + i, 322 + i] = (10, 10, 10)
        clean = glyphs_to_clean(image, box, 26)
        self.assertFalse(clean[187:194, 299:327].any())

    def test_dashed_line_and_lone_speck_are_not_dots(self):
        # Grand Blue 102 p3: the dashes of a dotted line of the drawing run down past the text,
        # one under the other, and a lone speck of dust sits by it.  Neither is a row of "...".
        image, box, _ = self.small_dots()
        for y in (180, 186, 192):
            image[y - 1:y + 1, 299:301] = (10, 10, 10)
        image[187:189, 320:322] = (10, 10, 10)
        clean = glyphs_to_clean(image, box, 26)
        self.assertFalse(clean[178:194, 297:303].any())
        self.assertFalse(clean[185:191, 318:324].any())

    def test_light_specks_are_not_dots(self):
        # Light screentone specks around the text (cap146 p178) are not punctuation.
        image, box, dots = self.small_dots(colour=(170, 170, 170))
        clean = glyphs_to_clean(image, box, 26)
        self.assertFalse(clean[130:134, 228:248].any())

    def test_small_print_is_not_dots(self):
        # The small print under a big title (a form, Grand Blue 102 p4): thin strokes of tiny
        # letters are not punctuation, whatever the title's line height.
        image = self.page()
        image[100:300, 120:400] = 250
        cv2.putText(image, "TITLE", (160, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (10, 10, 10), 4)
        for x in range(170, 300, 14):  # letters "c" of hairline small print
            cv2.ellipse(image, (x, 194), (4, 4), 0, 45, 315, (60, 60, 60), 1)
        found = bubble_glyphs(image, (155, 130, 340, 204), 42, dots=True)
        self.assertFalse(found[186:204, 160:340].any())

    def test_cleaning_stays_off_the_outline(self):
        image, _, _ = self.dotted()
        cv2.putText(image, "EDGE", (60, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)  # touches the outline
        clean = glyphs_to_clean(image, (148, 146, 322, 172), 26)
        self.assertFalse(clean[190:215, 40:58].any())


class PageRowsTest(unittest.TestCase):
    """Regions lying only in the borrowed neighbour strips are not translated."""

    def test_only_regions_touching_the_page_are_kept(self):
        from types import SimpleNamespace
        from engine_compat import on_page
        above = SimpleNamespace(xyxy=(0, 10, 50, 90))
        crossing = SimpleNamespace(xyxy=(0, 90, 50, 130))
        inside = SimpleNamespace(xyxy=(0, 300, 50, 340))
        below = SimpleNamespace(xyxy=(0, 1010, 50, 1060))
        kept, skipped = on_page([above, crossing, inside, below], (100, 1000))
        self.assertEqual(kept, [crossing, inside])
        self.assertEqual(skipped, [above, below])

    def test_without_a_strip_everything_is_kept(self):
        from types import SimpleNamespace
        from engine_compat import on_page
        regions = [SimpleNamespace(xyxy=(0, 0, 10, 10))]
        self.assertEqual(on_page(regions, None), (regions, []))


if __name__ == "__main__":
    unittest.main()


class GoldStandardTextTest(unittest.TestCase):
    def test_leading_ellipsis_has_no_space(self):
        self.assertEqual(quality.normalize_spacing("… mas eu"), "…mas eu")  # TBATE 240 p30
        self.assertEqual(quality.normalize_spacing("Ok… Vamos"), "Ok… Vamos")

    def test_lost_negation_asks_again(self):
        notes = quality.translation_problems(["I'M NOT FAMILIAR WITH IT"], ["Estou familiarizado com isso."])
        self.assertTrue(any("negation" in n for n in notes))
        for source, text in (("I'M NOT FAMILIAR", "Não conheço."), ("ISN'T IT GREAT?", "Que ótimo, né?"),
                             ("I CAN'T WAIT!", "Mal posso esperar!"), ("NO ONE CAME", "Ninguém veio."),
                             ("I CANNOT ALLOW THIS", "Isso é inaceitável."), ("HELLO", "Olá.")):
            self.assertFalse(quality.lost_negation(source, text), source)

    def test_stage_direction_tag_asks_again(self):
        # Manga teste 2 p4: "EH?" came back "<gasp>" and was lettered so.
        notes = quality.translation_problems(["EH?", "IS THIS LIKE A TOUR"], ["<gasp>", "Isso é tipo um tour?"])
        self.assertEqual(len(notes), 1, notes)
        self.assertTrue(notes[0].startswith("<|1|>"), notes)
        self.assertEqual(quality.translation_problems(["EH?"], ["Hã?"]), [])

    def test_translation_leaving_out_most_lines_asks_again(self):
        # Manga teste 2 p4: a note of three lines came back as its first two words, and the other
        # lines were cleaned off and never lettered.
        source = "SOME KIND OF MOVE (LOOK IT UP IN THE BOOK, I WILL SAY NO MORE) (THE MOVE)"
        notes = quality.translation_problems([source], ["Algum golpe"])
        self.assertTrue(any("leaves out most" in n for n in notes), notes)
        for source, text in (("SO THEN, WHY NOT BEGIN WITH THE RED ONE", "Então, por que não começar pelo vermelho?"),
                             ("HERE'S WHAT WE'RE DOING TODAY", "Eis o plano."), ("LE- LEAVE IT!", "Dei- Deixa isso!")):
            self.assertFalse(quality.dropped_most(source, text), source)
        # Manga teste 2 p4: the long aside of a footnote left out, the name and its repetition kept.
        source = "GRAND SPIN MOVE (SEE THE OLD BOOK FOR IT, I WILL SAY NO MORE (THE SPIN)"
        self.assertTrue(quality.dropped_most(source, "Grande golpe do giro (O Giro)"))
        # The aside translated without its brackets, or with them, is no loss.
        self.assertFalse(quality.dropped_most(source, "Grande giro: veja o livro antigo, não direi mais. O giro"))
        self.assertFalse(quality.dropped_most(source, "Grande giro (veja o livro antigo (O giro)"))
        # A short aside dropped from a long line is the AI's choice of words.
        self.assertFalse(quality.dropped_most("SO THEN, WHY NOT ALL BEGIN WITH THE RED ONE (SIGH)",
                                              "Então, por que não começamos todos pelo vermelho?"))

    def test_block_with_a_line_the_ocr_could_not_read_stays_as_drawn(self):
        # Manga teste 2 p14: a note in a handwritten font; only its last line was read, and
        # translated alone it said something else beside the English lines above it.
        read = [np.array([[30, 140], [600, 140], [600, 162], [30, 162]])]
        above = [(30, 90, 640, 112), (30, 115, 620, 137)]
        self.assertTrue(quality.unread_in_block(read, above))
        # A small mark beside the bubble, a line of another size, or one far away is no reason.
        for unread in ([(610, 140, 640, 162)], [(30, 70, 640, 110)], [(30, 400, 640, 422)]):
            self.assertFalse(quality.unread_in_block(read, unread), unread)
        self.assertFalse(quality.unread_in_block(read, []))
        # A note beside the bubble, in letters of the same size, is another block (p5).
        self.assertFalse(quality.unread_in_block(read, above, inside=lambda box: False))
        self.assertTrue(quality.unread_in_block(read, above, inside=lambda box: True))

    def test_numbers_spaced_by_the_engine_are_joined_again(self):
        # Manga teste 2 p6, p7: the engine's cleanup spaced "3,67" and "4.014".
        self.assertEqual(quality.rejoin_numbers("(500¥=3, 67US$ em 24/07/2022)", "(500¥=3.67US$ AS OF"),
                         "(500¥=3,67US$ em 24/07/2022)")
        self.assertEqual(quality.rejoin_numbers("Redução de 4. 014 ienes", "4014 YEN REDUCTION"),
                         "Redução de 4.014 ienes")
        self.assertEqual(quality.rejoin_numbers("1, 2, 3, já!", "1, 2, 3, GO!"), "1, 2, 3, já!")
        self.assertEqual(quality.rejoin_numbers("Às 10, 30 pessoas", "AT 10, 30 PEOPLE"), "Às 10, 30 pessoas")
        # A count written with K is spelled out in thousands.
        self.assertEqual(quality.rejoin_numbers("Desconto de 25. 000 pontos", "25K POINTS OFF"),
                         "Desconto de 25.000 pontos")
        self.assertEqual(quality.rejoin_numbers("Às 25, 000 pessoas", "AT 25, NO ONE"), "Às 25, 000 pessoas")

    def test_english_kept_in_the_answer_asks_again(self):
        # Manga teste 2 p6: a currency note with its date came back with the date still in English,
        # and was lettered so.
        notes = quality.translation_problems(["(200€=9.10US$ AS OF 3 MARCH 2019)"],
                                             ["(200€=9,10US$ as of 3 March 2019)"])
        self.assertTrue(any("English" in n for n in notes), notes)
        # Words both languages have ("as", "me", "no"), names and one stray word are no reason.
        for source, text in (("AS OF TODAY", "A partir de hoje, as aulas"), ("TELL ME NO LIES", "Não me minta"),
                             ("THE GREEN LEAF STORE", "A loja Green Leaf"), ("THE END", "The End")):
            self.assertFalse(any("English" in n for n in quality.translation_problems([source], [text])), source)

    def test_a_bare_no_is_a_negation(self):
        for source, text in (("NO,", "Ora,"), ("OH NO!", "Ah!"), ("NO, ME!!", "Eu!!")):
            self.assertTrue(quality.lost_negation(source, text), source)
        for source, text in (("NO,", "Não,"), ("OH NO!", "Ah, não!"), ("NO. 1 IN CLASS", "O nº 1 da turma"),
                             ("NOAH!", "Noah!"), ("YES!", "Sim!")):
            self.assertFalse(quality.lost_negation(source, text), source)

    def test_stacked_orphan_lines_are_a_paragraph(self):
        h = 20
        para = [(100, 100 + i * 24, 180 + (i % 2) * 10, 120 + i * 24) for i in range(4)]
        stray = [(400, 300, 440, 320)]
        kept = quality.paragraph_lines(para + stray, h)
        self.assertEqual(sorted(kept), sorted(para))
        self.assertEqual(quality.paragraph_lines(stray, h), [])


class OuroTwoTest(unittest.TestCase):
    """What the second gold-standard round showed."""

    def test_ocr_mixups_are_undone(self):
        cases = {
            "TM LINEAMILIAR WITH THE WALL": "I'M UNFAMILIAR WITH THE WALL",  # TBATE 240 p32
            "YOUR ARMS BEING PULLEO": "YOUR ARMS BEING PULLED",             # Grand Blue p45
            "I BORE L/TTLE FONDNESS": "I BORE LITTLE FONDNESS",
            "PRAISEO YOUR STRATEGIO ACUMEN": "PRAISED YOUR STRATEGIC ACUMEN",
            "THEY COVERED /T UP.": "THEY COVERED IT UP.",
            "BVT JVST ONCE": "BUT JUST ONCE",          # Manga teste 2: a "U" drawn like a "V"
            # Manga teste 2 p5, p7: the hyphen repeated, or only at the start of the next line.
            "WAS TREMEN- -DOUS !?": "WAS TREMENDOUS !?",
            "PERH -APS THIS": "PERHAPS THIS",
            "THEIR SUN- -LIGHT ROOM": "THEIR SUNLIGHT ROOM",
        }
        for source, expected in cases.items():
            self.assertEqual(quality.fix_ocr_words(source)[0], expected)
        for kept in ("OOH! CARIA LOVES THOSE.", "THATS OKAY. SHOULDNT YOU", "COMMANDER VIRION",
                     "ALBOLD, BACK TO ELSHIRE", "Mixed case words like Pulleo", "HUH?",
                     "VIVID VELVET VOWS", "SCORE 3 -2"):
            self.assertEqual(quality.fix_ocr_words(kept)[0], kept)
        self.assertEqual(quality.fix_ocr_words("THE PULLEO", keep=["PULLEO"])[0], "THE PULLEO")

    def test_second_reading_of_the_same_letters_is_dropped(self):
        boxes = [(181, 478, 240, 527), (177, 469, 239, 535), (600, 100, 700, 200)]
        self.assertEqual(quality.duplicate_regions(boxes, ["GOT IT!", "8E", "SORRY"]), {1})
        self.assertEqual(quality.duplicate_regions(boxes[:1] + boxes[2:], ["GOT IT!", "SORRY"]), set())

    def test_stutter_keeps_the_word_lowercase(self):
        self.assertEqual(quality.tidy_start("E-Eu tô com medo, Grey."), "E-eu tô com medo, Grey.")
        self.assertEqual(quality.tidy_start("A-Arthur, espera", names={"Arthur"}), "A-Arthur, espera")

    def test_feminine_after_estar_needs_a_woman(self):
        notes = quality.translation_problems(["YOU MUST BE WORRIED ABOUT EVERYONES SAFETY."],
                                             ["Você deve estar preocupada com a segurança de todos."])
        self.assertTrue(any("feminine" in n for n in notes))


class OuroThreeTest(unittest.TestCase):
    def test_small_text_inside_a_big_box_is_not_a_duplicate(self):
        # Grand Blue p43/p55: "SORRY" under a "FULL YALL" box four times its size is another text.
        boxes = [(595, 1583, 690, 1625), (518, 1587, 691, 1687)]
        self.assertEqual(quality.duplicate_regions(boxes, ["SORRY", "FULL YALL."]), set())
        same = [(100, 100, 200, 150), (95, 98, 205, 160)]
        self.assertEqual(quality.duplicate_regions(same, ["GOT IT!", "GOTIT 8E 3"]), {1})

    def test_english_sound_effects(self):
        for sfx in ("VLOOSH", "SPLOOSH!", "GRRR", "KONK", "R", "K."):
            self.assertTrue(quality.english_sound_effect(sfx), sfx)
        for word in ("BOB", "NO!", "HELLO", "TOKITA", "I JUST CANT GET IT!", "I...", "A", "O!", "H?"):
            self.assertFalse(quality.english_sound_effect(word), word)

    def test_sound_words_that_are_english_words_stay_drawn(self):
        # Grand Blue 106 p43: "CLICK" alone in a balloon, read "K CLICK" (the column's last letter
        # twice), was translated "CLIC" over a smear of the old letters.  A sound is an action,
        # drawn as it is; the same word in a sentence is speech.
        for sfx in ("CLICK", "K CLICK", "CLICK!", "KNOCK KNOCK", "BANG!!", "CLICK CLICK", "TICK TOCK..."):
            self.assertTrue(quality.english_sound_effect(sfx), sfx)
        for word in ("CLICK IT!", "I HEARD A BANG", "KNOCK IT OFF!", "A CLICK?", "SNAPPED", "BOOM?", "CRASH?!", "KNOCK, KNOCK.", "POP."):
            self.assertFalse(quality.english_sound_effect(word), word)

    def test_stretched_words_are_speech_and_cries_stay_drawn(self):
        # One Piece 1161 p16: a shouted "YEAAAH" stayed in English as a drawn effect.
        for word in ("YEAAAH!!", "NOOOO!", "WHAAAT?!", "GOOOOD"):
            self.assertFalse(quality.english_sound_effect(word), word)
        # A cry that reads the same in Portuguese, an effect word stretched, and a cry broken
        # over two lines (p7 "GYAA- / AAA!!") stay as drawn.
        for sfx in ("AAAAH", "UHHH", "AAAAAGH", "KYAAA", "BOOOM", "GYAA- AAA!!", "SPLOO- OOSH"):
            self.assertTrue(quality.english_sound_effect(sfx), sfx)
        # A stutter broken over two lines is speech, as before.
        for word in ("SOME- THING", "NO- NOOOO!", "WHA- WHAAAT?!", "WAIT- WAAAIT!"):
            self.assertFalse(quality.english_sound_effect(word), word)


class AddedNegationTest(unittest.TestCase):
    def test_added_negation_asks_again(self):
        # TBATE 238 p42: "I WANT TO FIGHT IN THE WAR!" -> "Eu não quero lutar na guerra!"
        notes = quality.translation_problems(["I WANT TO FIGHT IN THE WAR!"], ["Eu não quero lutar na guerra!"])
        self.assertTrue(any("no negation" in n for n in notes))
        for source, text in (("COUNT ME IN!", "Não quero ficar de fora!"), ("I DONT WANT IT", "Não quero."),
                             ("AS IF...", "Até parece..."), ("IM UNFAMILIAR WITH IT", "Não conheço.")):
            self.assertFalse(quality.added_negation(source, text), source)



class MisreadNameTest(unittest.TestCase):
    """Manwha teste p64: a name read with one letter off into an English word, so the
    dictionary fix left it, and the AI wrote the wrong name.  The pair goes to the AI as a
    hint; the text itself is never changed ("DID MARA TELL YOU?" is a name and a verb)."""

    def test_one_letter_off_in_a_known_name(self):
        keep = ["MARA KELL", "IRON FIST MASTER"]
        self.assertEqual(quality.misread_names("[HELPER, MARA TELL HAS FALLEN!]", keep), [("MARA TELL", "MARA KELL")])
        # A misread name learned earlier ("MARA TELL") never hides the right one, nor is the name to write.
        self.assertEqual(quality.misread_names("MARA TELL WON.", ["MARA TELL", "MARA KELL"]), [("MARA TELL", "MARA KELL")])
        self.assertEqual(quality.misread_names("MARA KELL WON.", ["MARA TELL", "MARA KELL"]), [])

    def test_other_words_stay(self):
        keep = ["MARA KELL", "RED DRAGON", "KAI", "SATO YUKI", "KIM MINJI", "KIM MINJU"]
        for text in ("MARA TOLD ME.", "MARA, TELL HIM!", "BED DRAGON",   # a different word, apart, or common words only
                     "MARA KELLY", "KAY!", "MORA TELL",                    # another length, one word, two letters off
                     "SATO YUKO", "NARA KELL",                             # the word read is no English word: another person
                     "KIM MINJI", "KIM MINJU"):                            # two known names, none an English word
            self.assertEqual(quality.misread_names(text, keep), [], text)


class PortugueseCheckTest(unittest.TestCase):
    """op1153-6a: Spanish words, a superlative with the wrong gender and a doubled word."""

    def test_spanish_words_ask_again(self):
        notes = quality.translation_problems(["THANKS TO YOUR HELP, WE MADE IT."], ["Gracias à sua ajuda, conseguimos."])
        self.assertTrue(any("Spanish" in n and "Gracias" in n for n in notes))
        notes = quality.translation_problems(["IT IS VERY GOOD, SIR."], ["Está muy bom, senhor."])
        self.assertTrue(any("Spanish" in n for n in notes))
        notes = quality.translation_problems(["SHE GREW STRONGER."], ["Ela se desenvolvió mais forte."])
        self.assertTrue(any("Spanish" in n for n in notes))
        # A name from the source and plain Portuguese never trigger it.
        for source, text in (("REINA, WAIT!", "Reina, espera!"), ("THANK YOU!", "Obrigado!"),
                             ("ASK MUNOZ.", "Pergunta pro Muñoz."), ("MUÑOZ, WAIT!", "Muñoz, espera!"),
                             ("I'LL DO IT NOW", "Vou fazer agora."), ("WHERE?", "Onde?")):
            self.assertFalse(any("Spanish" in n for n in quality.translation_problems([source], [text])), text)

    def test_superlative_keeps_the_gender_of_de_todos(self):
        notes = quality.translation_problems(["THE SADDEST OF ALL THE BIRDS"],
                                             ["O mais triste de todas as aves"])
        self.assertTrue(any("gender" in n for n in notes))
        # A woman in a mixed group is "a mais forte de todos": only "o ... de todas" is flagged.
        for text in ("A mais triste de todas as aves", "O mais forte de todos!",
                     "Ela é a mais rápida de todas.", "Ela é a mais forte de todos nós."):
            self.assertFalse(any("gender" in n for n in quality.translation_problems(["X"], [text])), text)

    def test_participle_agrees_with_its_verb(self):
        # Manwha teste p64: "...HAS BEEN KILLED!" came back "...foi mortos!".
        for text in ("O mestre foi mortos!", "Eles foram derrotado.", "A porta está abertas."):
            notes = quality.translation_problems(["X"], [text])
            self.assertTrue(any("agree" in n for n in notes), text)
        for text in ("O mestre foi morto!", "Eles foram derrotados.", "Ela foi presa.", "Foi pros lados de lá.",
                     "É obrigado a ir.", "Eles estão cansados.", "Os soldados foram vistos.",
                     "Os humanos são comida.", "Eles são piada.", "Vocês são parada dura!",  # nouns, not participles
                     "A gente foi convidados pra festa."):                                    # spoken Portuguese
            self.assertFalse(any("agree" in n for n in quality.translation_problems(["X"], [text])), text)

    def test_doubled_word_asks_again(self):
        notes = quality.translation_problems(["WHY ARE YOU SO QUIET?"],
                                             ["Por que você tá tá tão quieto?"])
        self.assertTrue(any("tá tá" in n for n in notes))
        notes = quality.translation_problems(["BACK SOON. WHY SO QUIET?"], ["Já já volto. Por que tão tão quieto?"])
        self.assertTrue(any("tão tão" in n for n in notes))
        # Laughs, stutters and repetitions the original also has stay.
        for source, text in (("HA HA HA!", "Ha ha ha!"), ("C-CONGRATULATIONS!", "P-parabéns!"),
                             ("NO, NO, NO!", "Não, não, não!"), ("RUN, RUN!", "Corre, corre!"),
                             ("BZZZT BZT", "Bzzz bzzz"), ("HAHAHA!", "Ha ha ha!"), ("BYE-BYE!", "Tchau tchau!"),
                             ("SOON.", "Já já."), ("WHAT IS THIS?", "O que que é isso?"),
                             ("UH-OH.", "Oh oh.")):
            self.assertFalse(any("twice" in n for n in quality.translation_problems([source], [text])), text)

    def test_answer_equal_to_the_source_reads_the_same_only_without_english(self):
        # op1161 p16 and Grand Blue 106 p23: the AI answered an interjection, a scream and the
        # OCR of a vertical phone buzz unchanged; the engine dropped all three as untranslated.
        for source in ("OH..", "HMMM...", "AAAH!!", "GUHA- AAA!!!", "HAHAHA!", "BZZZT", "ZORVAN!!"):
            self.assertEqual(quality.unchanged_english(source), [], source)
        for source, words in (("YEAAAH!!!", ["YEAAAH"]), ("NOOO!", ["NOOO"]), ("WAIT!", ["WAIT"]),
                              ("Z 6ZZZ U Z BZZZ", ["Z", "6ZZZ", "U", "Z"]), ("I...", ["I"]), ("HE...", ["HE"])):
            self.assertEqual(quality.unchanged_english(source), words, source)
        # A name of the page or of the glossary is no English, even when it is also a word,
        # and a plain double letter is no held one ("VELLVET" is not "velvet").
        self.assertEqual(quality.unchanged_english("MAX!!!", {"Max"}), [])
        self.assertEqual(quality.unchanged_english("IRON PEAKS!", {"Iron Peaks"}), [])
        self.assertEqual(quality.unchanged_english("SHAGGY", ()), ["SHAGGY"])
        self.assertEqual(quality.unchanged_english("VELLVET!"), [])

    def test_unchanged_answer_with_english_asks_again(self):
        notes = quality.translation_problems(["Z 6ZZZ BZZZ", "WAIT FOR ME!"], ["Z 6ZZZ BZZZ", "Me espera!"])
        self.assertEqual(len(notes), 1)
        self.assertTrue(notes[0].startswith("<|1|>") and "unchanged" in notes[0])
        # What already reads the same in Portuguese costs no second request.
        for source, text in (("OH..", "Oh.."), ("GUHA- AAA!!!", "GUHA- AAA!!!"), ("ZORVAN!!", "Zorvan!!")):
            self.assertFalse(any("unchanged" in n for n in quality.translation_problems([source], [text])), text)
        notes = quality.translation_problems(["OH, MAX!!!", "MAX!!!"], ["Ah, Max!!!", "Max!!!"])
        self.assertFalse(any("unchanged" in n for n in notes))
        notes = quality.translation_problems(["MAX!"], ["Max!"], [{"source": "MAX", "target": "Max"}])
        self.assertFalse(any("unchanged" in n for n in notes))

    def test_lone_letter_answer_never_wins_the_second_try(self):
        # Grand Blue 106 p23: the vertical buzz came back as a lone "V", lettered big in the box.
        self.assertTrue(any("is a lone letter" in n for n in quality.translation_problems(["Z 6ZZZ BZZZ"], ["Z"])))
        for source, text in (("A...", "A..."), ("AND?", "E?"), ("OH!", "Ó!"), ("OOOH!", "Ô!"), ("Z!", "Z!")):
            self.assertFalse(any("is a lone letter" in n for n in quality.translation_problems([source], [text])), text)


    def test_placeholder_tag_never_wins_the_second_try(self):
        # Manga teste p9: "WHAT SAY YOU?" came back "【SFX】" and was lettered in the bubble.
        for text in ("【SFX】", "[SFX]", "(SFX)", "<sound effect>", "[efeito sonoro]", "SFX", "[Onomatopeia]"):
            notes = quality.translation_problems(["WHAT SAY YOU?"], [text])
            self.assertTrue(any("placeholder" in n for n in notes), text)
        # A real line, a window in brackets and a source that is the tag itself stay.
        for source, text in (("WHAT SAY YOU?", "O que me diz?"), ("[LEVEL UP!]", "[Subiu de nível!]"),
                             ("SFX", "SFX"), ("BOOM!", "BUM!"), ("IF...", "Se..."), ("NOTHING.", "Nada."),
                             ("A SOUND?", "Um som?")):
            self.assertFalse(any("placeholder" in n for n in quality.translation_problems([source], [text])), text)

class BubbleScanTest(unittest.TestCase):
    """Small white bubbles the detector missed (Grand Blue pp. 19/27)."""

    def page(self, text="I SEE.", shape="ellipse"):
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (700, 700), (150, 150, 150))
        d = ImageDraw.Draw(img)
        if shape == "ellipse":
            d.ellipse((250, 250, 450, 400), fill="white", outline="black", width=3)
        else:  # a jagged burst
            pts = []
            for k in range(24):
                r = 110 if k % 2 else 60
                a = np.pi * k / 12
                pts.append((350 + r * np.cos(a), 325 + r * np.sin(a)))
            d.polygon(pts, fill="white", outline="black")
        font = ImageFont.truetype(str(Path(__file__).resolve().parents[1] / "fonts" / "ComicNeue-Bold.ttf"), 26)
        w = d.textlength(text, font=font)
        d.text((350 - w / 2, 312), text, fill="black", font=font)
        return np.array(img)

    def test_finds_text_in_undetected_bubble(self):
        found = quality.bubble_text_lines(self.page(), [])
        self.assertEqual(len(found), 1)
        bubble, rows, letters = found[0]
        self.assertEqual(len(rows), 1)
        x0, y0, x1, y1 = rows[0]
        self.assertTrue(300 < x0 < 350 < x1 < 400 and 300 < y0 < y1 < 350, rows[0])
        self.assertTrue(letters[y0:y1, x0:x1].any())

    def test_bubble_with_a_detected_box_is_skipped(self):
        self.assertEqual(quality.bubble_text_lines(self.page(), [(320, 310, 380, 340)]), [])

    def test_comma_at_the_end_of_a_short_row_is_part_of_it(self):
        # Webtoon p36: "NO," read without its comma came back as one CJK glyph and was dropped.
        page = self.page(text="NO,")
        # The letters' own ink, measured on the page: Pillow's subpixel placement varies by platform.
        ink = np.argwhere(page[300:350, 300:400].min(axis=-1) < 128) if page.ndim == 3 else np.argwhere(page[300:350, 300:400] < 128)
        right, bottom = 300 + int(ink[:, 1].max()) + 1, 300 + int(ink[:, 0].max()) + 1
        rows = quality.bubble_text_lines(page, [])[0][1]
        self.assertGreaterEqual(rows[0][2], right - 1, rows)
        self.assertGreaterEqual(rows[0][3], bottom - 1, rows)

    def test_one_word_and_a_comma_reads_as_speech(self):
        for text in ("NO,", "YES,"):
            self.assertTrue(quality.reads_as_speech(text), text)
        for text in ("NO", "BAM,", "REEE,", ","):
            self.assertFalse(quality.reads_as_speech(text), text)

    def test_a_scanned_row_is_read_with_paper_around_it_inside_its_bubble(self):
        # Webtoon p36: flush with its ink, "NO," was read as one symbol and stayed in English.
        bubble = (100, 100, 300, 200)
        self.assertEqual(quality.scanned_line((150, 130, 230, 170), bubble), (148, 128, 232, 172))
        self.assertEqual(quality.scanned_line((120, 100, 280, 200), bubble), (115, 100, 285, 200))
        self.assertEqual(quality.scanned_line((140, 120, 160, 180), bubble), (116, 117, 184, 183))  # "I"

    def test_a_dot_far_from_the_row_is_not_its_punctuation(self):
        img = self.page(text="NO")
        rows = quality.bubble_text_lines(img, [])[0][1]
        x1, y1 = rows[0][2], rows[0][3]
        img[y1 - 4:y1, x1 + 20:x1 + 24] = 0
        self.assertEqual(quality.bubble_text_lines(img, [])[0][1], rows)

    def test_jagged_burst_and_empty_bubble_are_skipped(self):
        self.assertEqual(quality.bubble_text_lines(self.page(shape="burst"), []), [])
        self.assertEqual(quality.bubble_text_lines(self.page(text=""), []), [])

    def test_reads_as_speech(self):
        for text in ("MUSCLE?", "I SEE.", "HOW'S THAT?", "WHAT ARE YOU"):
            self.assertTrue(quality.reads_as_speech(text), text)
        for text in ("GRAB", "REEE", "", "ZZZT!"):
            self.assertFalse(quality.reads_as_speech(text), text)

    def test_reads_as_speech_with_words_run_together(self):
        # Webtoon p41: "THIS IS..." in a condensed font came back as "THISIS" and stayed in English as a sound.
        for text in ("THISIS", "ISTHAT", "ITSTHAT"):
            self.assertTrue(quality.reads_as_speech(text, joined=True), text)
            self.assertFalse(quality.reads_as_speech(text), text)  # only the bubble scan reads it so
        # Sounds that split into two dictionary pieces without a small word of speech, repeated
        # syllables and names stay drawn.
        for text in ("BADUMP", "AHAHA", "SHUDDER", "KABLAM", "HEHE", "NONO", "NOAH"):
            self.assertFalse(quality.reads_as_speech(text, joined=True), text)
        self.assertEqual(quality.spaced_words("THISIS..."), "THIS IS...")
        # More than one way to split, a contraction, a name and a longer line stay as read.
        for text in ("INEVER", "YOU'RE!", "NOAH!", "ISAW MYOLD"):
            self.assertEqual(quality.spaced_words(text), text)

    def test_hook_adds_scanned_lines_and_paints_mask(self):
        import asyncio
        import types
        from types import SimpleNamespace
        from engine_compat import repair_textlines

        class Quad:
            def __init__(self, pts, text, prob):
                self.pts, self.text, self.prob, self.direction = np.asarray(pts), text, prob, "h"
        fake = types.ModuleType("manga_translator.utils")
        fake.Quadrilateral = Quad
        package = types.ModuleType("manga_translator")
        package.utils = fake
        image = self.page()
        mask = np.zeros(image.shape[:2], np.uint8)
        async def detect(self, config, ctx):
            return [], mask, None
        ctx = SimpleNamespace(img_rgb=image)
        saved = {k: sys.modules.get(k) for k in ("manga_translator", "manga_translator.utils")}
        sys.modules.update({"manga_translator": package, "manga_translator.utils": fake})
        try:
            result = asyncio.run(repair_textlines(detect)(None, None, ctx))
        finally:
            for key, value in saved.items():
                if value is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = value
        self.assertEqual(len(result[0]), 1)
        self.assertEqual(len(ctx.mangalate_scanned), 1)
        self.assertTrue(result[1].any())
        self.assertFalse(mask.any())

    def test_scanned_sound_stays_as_art(self):
        from types import SimpleNamespace
        from engine_compat import scanned_sounds
        speech = SimpleNamespace(xyxy=(300, 310, 400, 340), text="I SEE.")
        sound = SimpleNamespace(xyxy=(300, 310, 400, 340), text="GRAB")
        outside = SimpleNamespace(xyxy=(10, 10, 60, 40), text="GRAB")
        kept, drawn = scanned_sounds([speech, sound, outside], [(250, 250, 450, 400)])
        self.assertEqual(kept, [speech, outside])
        self.assertEqual(drawn, [sound])


class LeakingBubbleScanTest(unittest.TestCase):
    """A white bubble whose outline is broken where it meets a light background.

    Found on a real page: a sound effect lettered across the bubble outline left gaps,
    the bubble white ran into the light sky of the panel, and the scan saw one jagged
    white area touching the sound effect box, so the speech stayed in English.
    """

    SOUND = (398, 300, 440, 470)  # vertical sound effect box across the gaps, mostly outside the bubble

    @staticmethod
    def font(size):
        from PIL import ImageFont
        return ImageFont.truetype(str(Path(__file__).resolve().parents[1] / "fonts" / "ComicNeue-Bold.ttf"), size)

    def page(self, content="text", gap=10):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (900, 1200), (120, 120, 120))
        d = ImageDraw.Draw(img)
        d.rectangle((420, 250, 600, 450), fill=(240, 240, 240))  # light sky beside the bubble
        d.ellipse((190, 250, 410, 550), fill="white", outline="black", width=4)
        if gap:  # the outline broken twice towards the sky, as between sound effect letters
            d.rectangle((395, 330, 425, 330 + gap - 1), fill="white")
            d.rectangle((395, 380, 425, 380 + gap - 1), fill="white")
        for k, y in enumerate(range(305, 465, 40)):  # the sound effect letters, dark, across the gaps
            d.text((404, y), "HUH!"[k], fill="black", font=self.font(30))
        if content == "text":
            font = self.font(26)
            for y, line in ((365, "WE CAN"), (400, "GO NOW.")):
                w = d.textlength(line, font=font)
                d.text((300 - w / 2, y), line, fill="black", font=font)
        elif content == "face":
            d.ellipse((255, 355, 345, 445), outline="black", width=3)
            d.ellipse((277, 382, 289, 394), fill="black")
            d.ellipse((311, 382, 323, 394), fill="black")
            d.arc((282, 406, 318, 424), 0, 180, fill="black", width=3)
        return np.array(img)

    def test_speech_in_a_bubble_open_to_a_light_background_is_found(self):
        found = quality.bubble_text_lines(self.page(), [self.SOUND])
        self.assertEqual(len(found), 1)
        bubble, rows, letters = found[0]
        self.assertEqual(len(rows), 2)
        self.assertLess(bubble[2], 430, bubble)  # the bubble alone, not the sky
        for x0, y0, x1, y1 in rows:
            self.assertTrue(200 < x0 < 300 < x1 < 400 and 350 < y0 < y1 < 450, rows)
        self.assertFalse(letters[:, 398:].any())  # the sound effect is not taken as speech

    def test_closed_bubble_touching_the_sound_box_is_unchanged(self):
        self.assertEqual(quality.bubble_text_lines(self.page(gap=0), [self.SOUND]), [])

    def test_face_in_an_open_bubble_is_not_speech(self):
        self.assertEqual(quality.bubble_text_lines(self.page(content="face"), [self.SOUND]), [])

    def test_open_bubble_already_detected_is_skipped(self):
        self.assertEqual(quality.bubble_text_lines(self.page(), [self.SOUND, (240, 360, 360, 440)]), [])

    def test_sky_alone_is_not_a_bubble(self):
        self.assertEqual(quality.bubble_text_lines(self.page(content=None), [self.SOUND]), [])


class GrazedBubbleScanTest(unittest.TestCase):
    """Grand Blue 102 p20: "S... / SORRY / ..." in a bubble whose white leaks out of a gap in
    the outline and only grazes the line boxes of the bubble next to it."""

    NEIGHBOUR = (306, 100, 400, 130)

    def page(self, mark=True):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (900, 1200), (120, 120, 120))
        d = ImageDraw.Draw(img)
        d.ellipse((100, 100, 260, 460), fill="white", outline="black", width=4)
        d.rectangle((215, 70, 300, 140), fill="white")  # the gap in the outline, open to a light patch
        font = LeakingBubbleScanTest.font(26)
        d.text((200, 150), "S", fill="black", font=font)  # stutter letter on its own, near the gap
        w = d.textlength("SORRY", font=font)
        d.text((180 - w / 2, 270), "SORRY", fill="black", font=font)
        d.text((165, 290), "...", fill="black", font=font)
        if mark:  # a stroke of the art inside the white
            d.line((235, 360, 238, 395), fill="black", width=3)
        return np.array(img)

    def test_bubble_that_only_grazes_a_neighbour_box_is_found(self):
        found = quality.bubble_text_lines(self.page(), [self.NEIGHBOUR])
        self.assertEqual(len(found), 1)
        _, rows, letters = found[0]
        self.assertEqual(len(rows), 2, rows)  # the word, then its dots: two rows of lettering
        (x0, y0, x1, y1), dots = rows
        self.assertTrue(130 < x0 < x1 < 230 and 270 < y0 < y1 < 305, rows)
        self.assertTrue(y1 <= dots[1] and x0 <= dots[0] < dots[2] <= x1, rows)
        self.assertTrue(letters[dots[1]:dots[3], dots[0]:dots[2]].any())  # the dots are cleaned too
        self.assertFalse(letters[355:400, 228:245].any())  # the art stroke stays

    def test_box_reaching_into_the_bubble_still_means_seen(self):
        self.assertEqual(quality.bubble_text_lines(self.page(), [(240, 90, 330, 130)]), [])


class TextBlockTest(unittest.TestCase):
    """Grand Blue 102 p3: a paragraph on the page beside a bubble's paragraph; the detector drew
    boxes across both ("I JUST  AS HE") and the two speeches were read and translated as one."""

    @staticmethod
    def lines(mask, texts, x, y, step=24, centre=False):
        boxes = []
        for i, text in enumerate(texts):
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            left = x - w // 2 if centre else x
            cv2.putText(mask, text, (left, y + i * step), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
            boxes.append((left - 1, y + i * step - h - 1, left + w + 1, y + i * step + 5))
        return boxes

    def page(self):
        mask = np.zeros((400, 520), np.uint8)
        # The last line of the page's paragraph runs under the bubble's: no straight gutter between them.
        left = self.lines(mask, ["I JUST", "KNOW IT", "COME BACK", "TO BITE", "IF WE GO AWAY"], 40, 140)
        right = self.lines(mask, ["LETS", "JUST DO", "AS HE", "SAYS."], 230, 92, centre=True)
        # The detector's boxes over the two rows the paragraphs share.
        merged = [(left[0][0], min(left[0][1], right[2][1]), right[2][2], max(left[0][3], right[2][3])),
                  (left[1][0], min(left[1][1], right[3][1]), right[3][2], max(left[1][3], right[3][3]))]
        return mask, left, right, [right[0], right[1]] + merged + left[2:]

    def test_box_across_two_paragraphs_is_cut(self):
        mask, left, right, boxes = self.page()
        cuts = quality.block_cuts(mask, boxes)
        self.assertEqual(sorted(cuts), [2, 3], cuts)
        for i, (l, r) in zip((2, 3), ((left[0], right[2]), (left[1], right[3]))):
            (a0, a1), (b0, b1) = cuts[i]
            self.assertTrue(abs(a0 - l[0]) <= 4 and abs(a1 - l[2]) <= 4 and abs(b0 - r[0]) <= 4 and abs(b1 - r[2]) <= 4,
                            (cuts[i], l, r))

    def test_lines_are_grouped_by_paragraph(self):
        mask, left, right, _ = self.page()
        groups = quality.block_groups(mask, left + right)
        self.assertEqual(sorted(sorted(g) for g in groups), [[0, 1, 2, 3, 4], [5, 6, 7, 8]])

    def test_wide_gap_in_one_paragraph_is_not_cut(self):
        # Spaced-out words in one bubble ("WAIT    WHAT"): one speech.
        mask = np.zeros((300, 520), np.uint8)
        boxes = self.lines(mask, ["HOLD ON,", "WAIT", "THIS IS", "TOO MUCH"], 200, 80, centre=True)
        (w, h), _ = cv2.getTextSize("WAIT", cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(mask, "WHAT", (boxes[1][2] + 30, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        boxes[1] = (boxes[1][0], boxes[1][1], boxes[1][2] + 32 + w, boxes[1][3])
        self.assertEqual(quality.block_cuts(mask, boxes), {})
        self.assertEqual(len(quality.block_groups(mask, boxes)), 1)

    def test_lone_line_beside_a_paragraph_is_not_cut(self):
        # One short line next to a paragraph (a name tag, a stray word): never split off on its own.
        mask = np.zeros((300, 520), np.uint8)
        boxes = self.lines(mask, ["THIS IS", "ONE SPEECH", "HERE."], 230, 80, centre=True)
        cv2.putText(mask, "OH", (60, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        boxes[1] = (58, boxes[1][1], boxes[1][2], boxes[1][3])
        self.assertEqual(quality.block_cuts(mask, boxes), {})


class DrawnSymbolTest(unittest.TestCase):
    """One Piece 1161 p8: an anger vein beside "HIM?!" was in the detector's line box and cleaned
    with the letters; p11: the bottom of a face drawn over a label was cleaned with it."""

    @staticmethod
    def line(text, vein_gap=None, x=80):
        gray = np.full((140, 320), 255, np.uint8)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.putText(gray, text, (x, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        left = x
        if vein_gap is not None:
            # Curved strokes, not on the row of the letters: one rises above it, one sits low.
            v = x - vein_gap - 22
            cv2.ellipse(gray, (v + 14, 66), (8, 11), 0, 100, 260, 0, 2)
            cv2.ellipse(gray, (v + 19, 70), (9, 7), 0, 200, 340, 0, 2)
            cv2.ellipse(gray, (v + 12, 86), (9, 5), 0, 180, 300, 0, 2)
            left = v
        quad = [[left - 2, 56], [x + w + 3, 56], [x + w + 3, 88], [left - 2, 88]]
        return gray, quad, (x, x + w)

    def test_symbol_at_the_end_of_a_line_is_kept(self):
        gray, quad, (lx0, lx1) = self.line("HIM?!", vein_gap=24)
        keep = quality.line_symbols(gray, np.array([quad]))  # region.lines as the engine gives them
        ink = gray < 110
        self.assertGreater((keep & ink)[:, :lx0 - 4].sum(), 40)
        self.assertEqual((keep & ink)[:, lx0:].sum(), 0)

    def test_symbol_is_kept_with_its_soft_rim(self):
        # One Piece 1161 p8: on a scanned page the strokes fade out over a couple of pixels; with
        # a 1 px margin the cleaner smeared that rim grey around the vein.
        gray, quad, (lx0, _) = self.line("HIM?!", vein_gap=24)
        gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
        keep = quality.line_symbols(gray, np.array([quad]))
        rim = (gray < 230)[:, :lx0 - 4]
        self.assertGreater(rim.sum(), 40)
        self.assertTrue(keep[:, :lx0 - 4][rim].all())

    def test_stroke_of_the_symbol_past_the_line_box_is_kept_too(self):
        # One Piece 1161 p8: one stroke of the vein rose above the line box (its centre outside
        # it); it was cleaned, and the rest of the vein stayed broken and smeared.
        gray, quad, (lx0, _) = self.line("HIM?!", vein_gap=24)
        v = lx0 - 24 - 22
        cv2.ellipse(gray, (v + 22, 52), (7, 6), 0, 180, 300, 0, 2)   # the stroke above the box
        # A letter of the line above, right over the vein: read, in its own line box, it is cleaned.
        cv2.putText(gray, "T", (v + 30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        above = [[v + 26, 18], [v + 50, 18], [v + 50, 42], [v + 26, 42]]
        keep = quality.line_symbols(gray, np.array([above, quad]))
        ink = gray < 110
        self.assertGreater((keep & ink)[44:56, v + 12:v + 32].sum(), 10)
        self.assertEqual((keep & ink)[18:42, v + 28:v + 50].sum(), 0)

    def test_letter_height_reads_the_capitals_and_not_the_line_box(self):
        # Line boxes reach a few pixels past the letters, and by how much varies (Manga teste
        # p13: capitals of 15 px in boxes of 21); the commas and dots do not set the height.
        gray = np.full((80, 260), 255, np.uint8)
        cv2.putText(gray, "WELL, I GUESS...", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        alone = np.full((80, 60), 255, np.uint8)
        cv2.putText(alone, "H", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        rows = np.flatnonzero((alone < 110).any(axis=1))
        capital = rows[-1] - rows[0] + 1
        box = [[6, 50 - capital - 6], [250, 50 - capital - 6], [250, 57], [6, 57]]
        self.assertLessEqual(abs(quality.letter_height(gray, [box]) - capital), 1)
        self.assertIsNone(quality.letter_height(gray, [[[6, 66], [250, 66], [250, 78], [6, 78]]]))  # no letters

    def test_letters_of_an_overlapping_line_are_not_symbols(self):
        # Manga teste 2 p7: the box of one line reached into the next bubble, over the "LL" of its
        # "I'LL" (a line of its own, a little higher); off the row of the wide line, they were kept
        # as a drawing and stayed in English.  A piece belongs to the line whose middle is nearest.
        gray = np.full((140, 360), 255, np.uint8)
        cv2.putText(gray, "I'LL GO", (60, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        cv2.putText(gray, "I'LL", (196, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        # The wide box takes in the "LL" (their middles are inside it) but not the "I'".
        wide = [[56, 73], [240, 73], [240, 96], [56, 96]]
        own = [[194, 58], [240, 58], [240, 84], [194, 84]]
        keep = quality.line_symbols(gray, np.array([own, wide]))
        self.assertFalse((keep & (gray < 110)).any())

    def test_letters_and_punctuation_are_not_symbols(self):
        for text in ("AH...", "...TO FIND", "WE   GO", "...?"):
            gray, quad, _ = self.line(text)
            self.assertFalse(quality.line_symbols(gray, [quad]).any(), text)

    def test_short_word_beside_a_drawing_is_left_as_before(self):
        # Two letters against three strokes: either end could be the drawing, so nothing changes.
        gray, quad, _ = self.line("GO", vein_gap=24, x=120)
        self.assertFalse(quality.line_symbols(gray, [quad]).any())

    @staticmethod
    def label(dark=False):
        paper, ink = (0, 255) if dark else (255, 0)
        gray = np.full((160, 240), paper, np.uint8)
        cv2.putText(gray, "Label", (80, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 2)
        # A face drawn right above the label: one big piece of ink reaching down to the text.
        cv2.circle(gray, (115, 55), 32, ink, 3)
        cv2.line(gray, (100, 85), (130, 92), ink, 3)
        return gray, [[78, 94], [146, 94], [146, 114], [78, 114]]

    def test_drawing_over_a_label_is_kept_and_the_letters_are_not(self):
        gray, quad = self.label()
        keep = quality.drawing_around(gray, np.array([quad]))
        self.assertTrue(keep[85:92, 100:131].any())
        self.assertEqual(keep[96:113, 80:145].sum(), 0)

    def test_dark_bubble_is_left_as_before(self):
        gray, quad = self.label(dark=True)
        self.assertFalse(quality.drawing_around(gray, [quad]).any())

    def test_letters_stacked_past_the_line_are_kept(self):
        # Manga teste 2 p2: a laugh written letter under letter down the outline, right past the
        # end of a line; its second letter went with the cleaning of the bubble.
        gray = np.full((200, 240), 255, np.uint8)
        cv2.putText(gray, "WORD", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
        line = [[56, 84], [118, 84], [118, 104], [56, 104]]
        for i, letter in enumerate("HAHA"):
            cv2.putText(gray, letter, (122 + 3 * i, 66 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 2)
        keep = quality.drawing_around(gray, [line], 18)
        stack = gray[50:130, 120:150] < 110
        self.assertTrue(keep[50:130, 120:150][stack].all())
        self.assertFalse(keep[84:105, 56:119].any())               # the letters of the line are cleaned
        # The neighbour: "!!" right after the line, beside it and not under it, goes with the line.
        gray = np.full((200, 240), 255, np.uint8)
        cv2.putText(gray, "WORD", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
        cv2.putText(gray, "! ! !", (122, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
        self.assertFalse(quality.drawing_around(gray, [line], 18).any())

    def test_bold_letters_of_the_next_speech_are_not_drawing(self):
        # Manga teste 2 p7: "WHA- / BUT" over "WHY?" in bold italics whose letters touch; the
        # joined "WHY?" was three line heights wide, read as a drawing beside "BUT" and left out
        # of the cleaning, and "Por quê?" was written over it.
        gray = np.full((160, 240), 255, np.uint8)
        cv2.putText(gray, "BUT", (90, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
        cv2.rectangle(gray, (70, 70), (170, 92), 0, -1)  # the joined bold letters of the next line
        above = [[86, 34], [140, 34], [140, 54], [86, 54]]
        below = [[66, 66], [174, 66], [174, 96], [66, 96]]
        self.assertTrue(quality.drawing_around(gray, [above], 18)[72:80, 80:130].all())  # as before, alone
        keep = quality.drawing_around(gray, [above], 18, text=[below])
        self.assertFalse(keep[66:97, 66:175].any())
        # A real drawing beside the label stays out of the cleaning with other text on the page.
        gray, quad = self.label()
        keep = quality.drawing_around(gray, np.array([quad]), text=[[[0, 140], [40, 140], [40, 158], [0, 158]]])
        self.assertTrue(keep[85:92, 100:131].any())


class GapCutTest(unittest.TestCase):
    """One Piece 1161 p7: "?!" in one bubble and "KOFF..." in the bubble grown out of it, one
    detector box over both; the region was taken for art and the speech stayed in English."""

    @staticmethod
    def page(left, right, gap, seam):
        gray = np.full((200, 400), 255, np.uint8)
        mask = np.zeros_like(gray)
        x = 60
        # Big letters in one bubble, smaller ones in the next, on one row.
        for text, scale, out in ((left, 1.2, None), (right, 0.6, None)):
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            for img, value in ((gray, 0), (mask, 255)):
                cv2.putText(img, text, (x, 112), cv2.FONT_HERSHEY_SIMPLEX, scale, value, 2)
            x += w + gap
        mid = 60 + cv2.getTextSize(left, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)[0][0] + gap // 2
        if seam:
            # The two outlines meet in notches that poke into the line from above and below.
            cv2.polylines(gray, [np.array([(mid - 12, 60), (mid, 84), (mid + 12, 60)])], False, 0, 2)
            cv2.polylines(gray, [np.array([(mid - 12, 140), (mid, 118), (mid + 12, 140)])], False, 0, 2)
        ys, xs = np.nonzero(mask)
        return mask, gray, [(int(xs.min()) - 2, 80, int(xs.max()) + 3, 120)]

    def test_line_across_the_seam_of_two_bubbles_is_cut(self):
        mask, gray, boxes = self.page("?!", "KOFF...", 40, seam=True)
        cuts = quality.gap_cuts(mask, gray, boxes)
        self.assertEqual(list(cuts), [0], cuts)
        self.assertEqual(len(cuts[0]), 2, cuts)
        (a0, ay0, a1, ay1), (b0, by0, b1, by1) = cuts[0]
        self.assertTrue(a1 < b0 and b1 >= boxes[0][2] - 4, cuts)
        # Each part as tall as its letters, not the whole box: small letters alone in a tall box read as noise.
        self.assertLess(by1 - by0, 0.6 * (boxes[0][3] - boxes[0][1]), cuts)

    def test_spaced_out_words_in_one_bubble_are_not_cut(self):
        # The same blank with only paper in it: one speech.
        mask, gray, boxes = self.page("?!", "KOFF...", 40, seam=False)
        self.assertEqual(quality.gap_cuts(mask, gray, boxes), {})

    def test_word_gap_by_the_seam_is_not_cut(self):
        # Words at their usual spacing never split, even with an outline near.
        mask, gray, boxes = self.page("?!", "KOFF...", 0, seam=True)
        self.assertEqual(quality.gap_cuts(mask, gray, boxes), {})

    def test_letters_the_mask_missed_are_not_a_seam(self):
        # One Piece 1161 p4: the mask missed the "TT" of "BATTLE-"; their ink in the blank of the
        # mask, touching the top and bottom of the tight box, is no bubble outline.
        gray = np.full((120, 300), 255, np.uint8)
        cv2.putText(gray, "BATTLE-", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        ys, xs = np.nonzero(gray < 128)
        box = (int(xs.min()) - 1, int(ys.min()), int(xs.max()) + 2, int(ys.max()) + 1)
        mask = np.where(gray < 128, 255, 0).astype(np.uint8)
        (w, _), _ = cv2.getTextSize("BA", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        (w2, _), _ = cv2.getTextSize("BATT", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        mask[:, 40 + w:40 + w2] = 0
        self.assertEqual(quality.gap_cuts(mask, gray, [box]), {})


class TextBlockRegionTest(unittest.TestCase):
    """The region the merge built over both paragraphs is split, and stays split, even in an open bubble."""

    class Block:
        def __init__(self, lines, texts, font_size=20, angle=0, prob=1.0, fg_color=None, bg_color=None):
            self.lines, self.texts = np.asarray(lines), list(texts)
            self.font_size, self.angle, self.prob = font_size, angle, prob
            self.fg_colors, self.bg_colors, self.horizontal = fg_color, bg_color, True
            pts = self.lines.reshape(-1, 2)
            self.xyxy = (*pts.min(axis=0), *pts.max(axis=0))

    def test_two_paragraphs_in_one_region_are_split(self):
        from engine_compat import join_split_blocks
        mask, left, right, _ = TextBlockTest().page()
        boxes = sorted(left + right, key=lambda b: b[1])
        texts = [f"L{i}" if b in left else f"R{i}" for i, b in enumerate(boxes)]
        block = self.Block([quad(*b) for b in boxes], texts)
        page = np.full((400, 520, 3), 255, np.uint8)  # one white page: the bubble is open to it
        out = join_split_blocks([block], page, mask)
        self.assertEqual(sorted(sorted(t[0] for t in b.texts) for b in out), [["L"] * 5, ["R"] * 4])
        self.assertEqual(len(join_split_blocks([block], page)), 1)  # without the mask: as before

    def test_pieces_of_one_paragraph_on_the_page_are_joined(self):
        # Grand Blue 102 p3: the text beside the bubble, written on the page (no bubble around it),
        # came out as "I JUST / KNOW IT'LL" and "COME BACK...", translated as two half sentences.
        from engine_compat import join_split_blocks
        mask, left, _, _ = TextBlockTest().page()
        mask[:, 200:] = 0
        page = noisy_art((520, 400))
        top = self.Block([quad(*b) for b in left[:2]], ["L0", "L1"])
        bottom = self.Block([quad(*b) for b in left[2:]], ["L2", "L3", "L4"])
        out = join_split_blocks([top, bottom], page, mask)
        self.assertEqual([b.texts for b in out], [["L0", "L1", "L2", "L3", "L4"]])
        self.assertEqual(len(join_split_blocks([top, bottom], page)), 2)  # without the mask: as before

    def test_pieces_of_one_paragraph_on_open_flat_page_are_joined(self):
        # Grand Blue 102 p3: the top piece sat on a flat, open gutter; the bubble search came back
        # with the piece's own box as if it were a bubble, so the rest of the paragraph stayed apart.
        from engine_compat import join_split_blocks
        mask, left, _, _ = TextBlockTest().page()
        mask[:, 200:] = 0
        page = np.full((400, 520, 3), 255, np.uint8)
        top = self.Block([quad(*b) for b in left[:2]], ["L0", "L1"])
        bottom = self.Block([quad(*b) for b in left[2:]], ["L2", "L3", "L4"])
        out = join_split_blocks([top, bottom], page, mask)
        self.assertEqual([b.texts for b in out], [["L0", "L1", "L2", "L3", "L4"]])

    def test_piece_in_a_closed_bubble_stays_apart_from_the_paragraph_outside(self):
        # The neighbour: a real bubble around the top piece still keeps the text below it apart.
        from engine_compat import join_split_blocks
        mask, left, _, _ = TextBlockTest().page()
        mask[:, 200:] = 0
        page = noisy_art((520, 400))
        cv2.ellipse(page, (90, 147), (85, 36), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(page, (90, 147), (85, 36), 0, 0, 360, (0, 0, 0), 3)
        top = self.Block([quad(*b) for b in left[:2]], ["L0", "L1"])
        bottom = self.Block([quad(*b) for b in left[2:]], ["L2", "L3", "L4"])
        self.assertEqual(len(join_split_blocks([top, bottom], page, mask)), 2)

    def test_pieces_in_a_tight_caption_box_stay_joined(self):
        # A narration box drawn close around its text: the bubble barely exceeds the lines, still one speech.
        from engine_compat import join_split_blocks
        mask, left, _, _ = TextBlockTest().page()
        mask[:, 200:] = 0
        page = noisy_art((520, 400))
        x0, y0 = min(b[0] for b in left) - 6, min(b[1] for b in left) - 6
        x1, y1 = max(b[2] for b in left) + 6, max(b[3] for b in left) + 6
        cv2.rectangle(page, (x0, y0), (x1, y1), (255, 255, 255), -1)
        cv2.rectangle(page, (x0, y0), (x1, y1), (0, 0, 0), 3)
        top = self.Block([quad(*b) for b in left[:2]], ["L0", "L1"])
        bottom = self.Block([quad(*b) for b in left[2:]], ["L2", "L3", "L4"])
        out = join_split_blocks([top, bottom], page, mask)
        self.assertEqual([b.texts for b in out], [["L0", "L1", "L2", "L3", "L4"]])
        self.assertEqual(len(join_split_blocks([top, bottom], page)), 1)  # the box alone joins them, as before

    def test_two_paragraphs_on_the_page_stay_apart(self):
        from engine_compat import join_split_blocks
        mask = np.zeros((400, 520), np.uint8)
        upper = TextBlockTest.lines(mask, ["ONE TEXT", "UP HERE"], 40, 100)
        lower = TextBlockTest.lines(mask, ["ANOTHER", "DOWN HERE"], 40, 178)  # a blank line and a half below
        a = self.Block([quad(*b) for b in upper], ["U0", "U1"])
        b = self.Block([quad(*b) for b in lower], ["D0", "D1"])
        self.assertEqual(len(join_split_blocks([a, b], noisy_art((520, 400)), mask)), 2)

    def test_one_paragraph_stays_one_region(self):
        from engine_compat import join_split_blocks
        mask, left, _, _ = TextBlockTest().page()
        mask[:, 200:] = 0
        block = self.Block([quad(*b) for b in left], [f"L{i}" for i in range(len(left))])
        out = join_split_blocks([block], np.full((400, 520, 3), 255, np.uint8), mask)
        self.assertEqual(len(out), 1)


class ContainedRegionTest(unittest.TestCase):
    """Grand Blue p25: the tilted "LIKE" had its own region inside "LOOKS / IORI SCORED..."."""

    def region(self, box, texts, lines):
        from types import SimpleNamespace
        return SimpleNamespace(xyxy=box, texts=texts, lines=lines)

    def absorb(self, outer, inner):
        pairs = sorted(list(zip(outer.lines, outer.texts)) + list(zip(inner.lines, inner.texts)))
        return self.region(outer.xyxy, [t for _, t in pairs], [y for y, _ in pairs])

    def test_inner_line_joins_in_reading_order(self):
        outer = self.region((1096, 1383, 1231, 1612), ["LOOKS", "IORI", "SCORED"], [1400, 1460, 1495])
        inner = self.region((1115, 1392, 1214, 1465), ["LIKE"], [1428])
        other = self.region((300, 1400, 400, 1450), ["DON'T"], [1420])
        out = quality.absorb_contained([outer, inner, other], self.absorb)
        self.assertEqual(len(out), 2)
        self.assertIn(["LOOKS", "LIKE", "IORI", "SCORED"], [r.texts for r in out])

    def test_separate_bubble_is_kept(self):
        outer = self.region((0, 0, 400, 400), ["A"], [10])
        inner = self.region((150, 150, 200, 180), ["B"], [160])
        out = quality.absorb_contained([outer, inner], self.absorb, inside=lambda a, b: False)
        self.assertEqual(len(out), 2)


class ColumnTest(unittest.TestCase):
    """Grand Blue p19: "YOU / GOTTA / RELAX." beside "THERE'S NO POINT / ... / THROUGH IT."."""

    def page(self):
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (500, 300), "white")
        d = ImageDraw.Draw(img)
        font = ImageFont.truetype(str(Path(__file__).resolve().parents[1] / "fonts" / "ComicNeue-Bold.ttf"), 24)
        right = ["THERE'S NO", "POINT", "TRYING", "TO POWER", "THROUGH"]
        left = {3: "YOU", 4: "GOTTA", 5: "RELAX."}
        boxes = []
        for row in range(6):
            y = 20 + 30 * row
            spans = []
            if row in left:
                d.text((40, y), left[row], fill="black", font=font)
                spans.append((40, 40 + int(d.textlength(left[row], font=font))))
            if row < len(right):
                w = int(d.textlength(right[row], font=font))
                d.text((260 - w // 2, y), right[row], fill="black", font=font)
                spans.append((260 - w // 2, 260 - w // 2 + w))
            boxes.append((min(s[0] for s in spans), y + 4, max(s[1] for s in spans), y + 28))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY), boxes

    def test_box_across_two_columns_is_cut(self):
        gray, boxes = self.page()
        cuts = quality.column_cuts(gray, boxes)
        self.assertEqual(sorted(cuts), [3, 4])
        gx0, gx1 = cuts[3]
        self.assertTrue(boxes[5][2] <= gx0 + 2 and gx1 <= 260 - 60, cuts)

    def test_one_paragraph_is_not_cut(self):
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (500, 200), "white")
        d = ImageDraw.Draw(img)
        font = ImageFont.truetype(str(Path(__file__).resolve().parents[1] / "fonts" / "ComicNeue-Bold.ttf"), 24)
        boxes = []
        for row, text in enumerate(["I THOUGHT I'D", "OVERCOME MY FEAR,", "BUT THE WATER", "STILL FREAKS ME OUT!"]):
            w = int(d.textlength(text, font=font))
            d.text((250 - w // 2, 20 + 30 * row), text, fill="black", font=font)
            boxes.append((250 - w // 2, 24 + 30 * row, 250 - w // 2 + w, 48 + 30 * row))
        self.assertEqual(quality.column_cuts(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY), boxes), {})

    def narrow_gutter(self, left_rows, right_rows):
        """Two columns 10 px apart; the first row's box runs across both, as the detector drew it."""
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (420, 260), "white")
        d = ImageDraw.Draw(img)
        font = ImageFont.truetype(str(Path(__file__).resolve().parents[1] / "fonts" / "ComicNeue-Bold.ttf"), 20)
        boxes = []
        for words, x_right, rows in ((left_rows, True, None), (right_rows, False, None)):
            for i, (text, y) in enumerate(words):
                w = int(d.textlength(text, font=font))
                x = 200 - w if x_right else 210
                d.text((x, y), text, fill="black", font=font)
                boxes.append((x, y + 3, x + w, y + 23))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY), boxes

    def test_two_columns_with_a_narrow_gutter_are_cut(self):
        # Grand Blue 102 p33: "I'LL HAVE THE DRINKS..." in small letters beside "THERE'S BEEN A
        # LITTLE MIX-UP!"; a white outline closes the gutter to 9 px, and one box ran across both.
        left = [("DRINKS", 50), ("REPLACED", 80), ("RIGHT", 110)]
        right = [("BEEN A", 56), ("LITTLE", 86), ("MIX-UP!", 116)]
        gray, boxes = self.narrow_gutter(left, right)
        across = (min(boxes[0][0], boxes[3][0]), 20, max(boxes[0][2], boxes[3][2]), 44)
        from PIL import Image, ImageDraw, ImageFont
        img = Image.fromarray(gray)
        d = ImageDraw.Draw(img)
        font = ImageFont.truetype(str(Path(__file__).resolve().parents[1] / "fonts" / "ComicNeue-Bold.ttf"), 20)
        d.text((200 - int(d.textlength("HAVE THE", font=font)), 21), "HAVE THE", fill=0, font=font)
        d.text((210, 21), "THERE'S", fill=0, font=font)
        gray = np.array(img)
        cuts = quality.column_cuts(gray, [across] + boxes)
        self.assertIn(0, cuts)
        gx0, gx1 = cuts[0]
        self.assertTrue(200 <= gx1 and gx0 <= 210, cuts)

    def test_one_line_split_in_two_boxes_is_not_two_columns(self):
        # A speech whose middle line the detector boxed in two pieces: one pair side by side only.
        left = [("I KNOW", 50)]
        right = [("WHAT", 50)]
        gray, boxes = self.narrow_gutter(left, right)
        from PIL import Image, ImageDraw, ImageFont
        img = Image.fromarray(gray)
        d = ImageDraw.Draw(img)
        font = ImageFont.truetype(str(Path(__file__).resolve().parents[1] / "fonts" / "ComicNeue-Bold.ttf"), 20)
        for text, y in (("YOU MEAN, BUT", 20), ("IT IS TOO LATE", 80)):
            w = int(d.textlength(text, font=font))
            d.text((205 - w // 2, y), text, fill=0, font=font)
            boxes.append((205 - w // 2, y + 3, 205 - w // 2 + w, y + 23))
        self.assertEqual(quality.column_cuts(np.array(img), boxes), {})

    def test_staggered_columns_are_cut_row_by_row(self):
        # Manga teste 2 p4: "HERE'S / WHAT / WE'RE / DOING / TODAY" beside "FIRST, / YOU'RE / GOING
        # / TO GET A / TASTE OF / EVERYONE'S / JOB." in one bubble; the detector boxed each row
        # across both columns, and the left column runs on under the right one ("EVERYONE'S"),
        # so no blank stripe crosses the whole stack.  The OCR read "HERE'S FIRST, WHAT YOU'RE...".
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (420, 300), "white")
        d = ImageDraw.Draw(img)
        font = ImageFont.truetype(str(Path(__file__).resolve().parents[1] / "fonts" / "ComicNeue-Bold.ttf"), 20)
        left = ["FIRST,", "YOU'RE", "GOING", "TO GET A", "TASTE OF", "EVERYONE'S JOB."]
        right = ["WHAT", "WE'RE", "DOING", "TODAY"]
        boxes = []
        for row, text in enumerate(left):
            y = 40 + 24 * row
            w = int(d.textlength(text, font=font))
            x = 190 - w // 2 + (40 if row == 5 else 0)  # the last row runs under the right column
            d.text((x, y), text, fill="black", font=font)
            spans = [(x, x + w)]
            if row < len(right):
                rx = 245 + 4 * row  # italics: the right column drifts as it goes down
                rw = int(d.textlength(right[row], font=font))
                d.text((rx, y + 6), right[row], fill="black", font=font)
                spans.append((rx, rx + rw))
            boxes.append((min(a for a, _ in spans), y + 3, max(b for _, b in spans), y + 29))
        gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
        cuts = quality.column_cuts(gray, boxes)
        self.assertEqual(sorted(cuts), [0, 1, 2, 3])
        for row, (gx0, gx1) in cuts.items():
            self.assertTrue(gx0 >= 190 + int(d.textlength(left[row], font=font)) // 2 - 22 and gx1 <= 245 + 4 * row + 4, cuts)

    def test_column_groups(self):
        self.assertEqual(quality.column_groups([(0, 0, 50, 10), (60, 0, 120, 10), (10, 12, 40, 22), (70, 12, 110, 22)]),
                         [[0, 2], [1, 3]])
        self.assertEqual(len(quality.column_groups([(0, 0, 100, 10), (20, 12, 80, 22), (40, 24, 140, 34)])), 1)

    def test_region_over_two_columns_is_split(self):
        from engine_compat import join_split_blocks

        class Block:
            def __init__(self, lines, texts, font_size=20, angle=0, prob=1.0, fg_color=None, bg_color=None):
                self.lines, self.texts = np.asarray(lines), list(texts)
                self.font_size, self.angle, self.prob = font_size, angle, prob
                self.fg_colors, self.bg_colors, self.horizontal = fg_color, bg_color, True
                pts = self.lines.reshape(-1, 2)
                self.xyxy = (*pts.min(axis=0), *pts.max(axis=0))
        rows = [(200, 0, 320, 20, "THERE'S NO"), (40, 30, 100, 50, "YOU"), (200, 30, 320, 50, "TO POWER"),
                (40, 60, 100, 80, "GOTTA"), (200, 60, 320, 80, "THROUGH")]
        block = Block([quad(*r[:4]) for r in rows], [r[4] for r in rows])
        out = join_split_blocks([block], np.full((300, 400, 3), 255, np.uint8))
        self.assertEqual(sorted(b.texts for b in out), [["THERE'S NO", "TO POWER", "THROUGH"], ["YOU", "GOTTA"]])


class BrokenWordTest(unittest.TestCase):
    """Words the letterer split across lines (Grand Blue p25 "ART- ISTRY" became "arte-ístria")."""

    def test_rejoined(self):
        cases = {"GIVE HIM POINTS FOR ART- ISTRY.": "GIVE HIM POINTS FOR ARTISTRY.",
                 "TOKITA IS STRAIN- ING?": "TOKITA IS STRAINING?",
                 "THATS ODDLY CONVINC ING.": "THATS ODDLY CONVINCING.",
                 "STOP PRETEND ING..": "STOP PRETENDING..",
                 "I'M SURE AZUSA- SAN APPRE- CIATED THAT!": "I'M SURE AZUSA-SAN APPRECIATED THAT!",
                 "HIGH- SCHOOL": "HIGH-SCHOOL"}
        for text, fixed in cases.items():
            self.assertEqual(quality.fix_ocr_words(text)[0], fixed)

    def test_name_or_cry_broken_across_lines(self):
        # One Piece 1161 p8/p9/p14: "NEP- TUNIANS" became "Nep-Tunians", "...FIRE- BLITZ" "fogo- Blitz".  A tail
        # that is no word of its own is the rest of the head; two words keep one hyphen without the space.
        cases = {"COME QUIETLY, YOU MAR- TIANS!!": "COME QUIETLY, YOU MARTIANS!!",
                 "COME QUIETLY, YOU ZOR- TANIANS!!": "COME QUIETLY, YOU ZORTANIANS!!",
                 "HELLO, PAT- RICIA!": "HELLO, PATRICIA!",     # a word as head, a name as a whole
                 "...STEEL- STORM!!": "...STEEL-STORM!!",
                 "BEL- LAAA!!": "BELLAAA!!"}
        for text, fixed in cases.items():
            self.assertEqual(quality.fix_ocr_words(text)[0], fixed)
        # A name of the glossary keeps its hyphen ("JI-HYUN" is found there, "JIHYUN" is not).
        self.assertEqual(quality.fix_ocr_words("THANK YOU, JI- HYUN!", keep={"Ji-hyun"})[0], "THANK YOU, JI-HYUN!")
        # A stutter repeats the head, also stretched; a word cut short before a name or a cry is
        # speech broken off; a tail the word list knows ("AAA") is left as it was: all untouched.
        for text in ("NO- NOOO!!", "STO- STOOOP!", "WHA- WHAT?!", "GYAA- AAA!!!", "STOP- STOOOOP!",
                     "HELP- HEEELP!", "WAIT- ZORAN!", "WHAT THE- GRAAAH!", "UGH- NNGH!"):
            self.assertEqual(quality.fix_ocr_words(text), (text, 0))

    def test_real_words_kept_apart(self):
        for text in ("WALK IN TO THE ROOM", "A LOT OF FUN", "THE KING IS DEAD", "I CAN SING", "WAIT-- WHAT"):
            self.assertEqual(quality.fix_ocr_words(text), (text, 0))

    def test_last_letter_echoed_after_the_punctuation_is_dropped(self):
        # Manga teste p15: "NICE CONTROL." was read "NICE CONTROL,L"; the AI took the stray "L" as the
        # start of the next speech and moved its "But" into this bubble.
        self.assertEqual(quality.fix_ocr_words("NICE CONTROL,L"), ("NICE CONTROL,", 1))
        self.assertEqual(quality.fix_ocr_words("WELL.L "), ("WELL. ", 1))
        # Another letter, a word, initials, no word before the punctuation, or a letter the speech goes
        # on after (a glued word "HI,I KNOW", "IDEA.A GOOD ONE", a stutter "WAIT,T-THAT"): untouched.
        for text in ("YES,I KNOW", "WELL,LOOK", "U.S.A", "A.A", "ZQX,X", "NICE CONTROL, L", "HI,I KNOW YOU",
                     "IT WAS AN IDEA.A GOOD ONE", "WAIT,T-THAT", "STOP!P-PLEASE", "WITH THIS.S SERVE"):
            self.assertEqual(quality.fix_ocr_words(text), (text, 0))


class OuroSevenTest(unittest.TestCase):
    def test_short_ocr_mixups(self):
        self.assertEqual(quality.fix_ocr_words("IWO BODIES IN PAIN")[0], "TWO BODIES IN PAIN")
        self.assertEqual(quality.fix_ocr_words("ITLL PASS RIGHI THROUGH--")[0], "ITLL PASS RIGHT THROUGH--")
        for text in ("A LIL?", "I GOTTA GO", "YOU AND THE"):
            self.assertEqual(quality.fix_ocr_words(text), (text, 0))

    def test_digit_read_inside_a_word(self):
        # One Piece 1161 p9/p10: "ADMIRA4" became "Vice Admirador" and "7AMMIT!!" was left in English as a
        # sound effect; a digit no confusion pair covers is tried as every letter.
        self.assertEqual(quality.fix_ocr_words("THE ADMIRA4 IS COMING")[0], "THE ADMIRAL IS COMING")
        self.assertEqual(quality.fix_ocr_words("7AMMIT!!")[0], "DAMMIT!!")
        self.assertEqual(quality.fix_ocr_words("WE HAVE NO CHOI4E")[0], "WE HAVE NO CHOICE")
        for text in ("I'M 6ORRY",      # SORRY and WORRY both fit: left to the translator
                     "THE 4TH FLOOR", "ON THE 2ND", "AT 10PM", "3D GLASSES", "MP3", "B4 YOU GO", "X2",
                     "TO SECTOR7", "ROUND2!"):  # a number after a word is no plural "S"
            self.assertEqual(quality.fix_ocr_words(text), (text, 0))

    def test_o_read_as_q_and_l_read_as_a_at_the_end_of_a_long_word(self):
        # Manga teste p22: "HOSPITAL" was read "HQSPITAA" and the AI wrote "as taxas da HQSPITAA";
        # One Piece 1153 "NATIONAA" the same way.  An "L" read as "A" is undone only after an "A" at
        # the end of a word of 5 letters or more: anywhere else it turned cries and names into
        # other words ("GAA!" into "GAL!", "MAIA" into "MAIL", the name "HELA" into "HELL").
        cases = {"WE NEED IT FOR HQSPITAA BILLS.": "WE NEED IT FOR HOSPITAL BILLS.",
                 "A MATTER OF NATIONAA PRIDE": "A MATTER OF NATIONAL PRIDE",
                 "HQLD ON!": "HOLD ON!"}
        for text, fixed in cases.items():
            self.assertEqual(quality.fix_ocr_words(text)[0], fixed)
        # Cries, names and words with a real Q or A: untouched.
        for text in ("AAAAH!!", "GAAAH", "KYAA!", "BAAA", "GYAA- AAA!!!", "HANA", "ARIA", "QATAR", "IRAQ",
                     "AQUA", "SHE IS A QUEEN", "GAA!", "GAAA!", "GAAA...", "PAA!", "GAA- AAA!", "NIA, WAIT!",
                     "I MET MAIA.", "AIRA", "SELA", "BALA", "TALA", "WALA", "DELA", "HELA"):
            self.assertEqual(quality.fix_ocr_words(text), (text, 0))

    def test_two_rows_of_letters_are_speech(self):
        self.assertFalse(quality.reads_as_speech("ASS"))
        self.assertTrue(quality.reads_as_speech("ASS", several_rows=True))
        self.assertFalse(quality.reads_as_speech("REEE", several_rows=True))

    def test_scan_follows_rows_below_the_white_area(self):
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (400, 500), (150, 150, 150))
        d = ImageDraw.Draw(img)
        # The bubble runs off the page; the scan only sees the closed part above the line,
        # as the letters of the second row closed it off on the page.
        d.rectangle((100, 200, 300, 520), fill="white", outline="black", width=3)
        font = ImageFont.truetype(str(Path(__file__).resolve().parents[1] / "fonts" / "ComicNeue-Bold.ttf"), 26)
        d.text((165, 252), "ASS-", fill="black", font=font)
        d.rectangle((100, 286, 300, 287), fill="black")
        d.text((150, 290), "HOLE...", fill="black", font=font)
        found = quality.bubble_text_lines(np.array(img), [])
        self.assertEqual([len(rows) for _, rows, _ in found], [2])


class ThroughLineTest(unittest.TestCase):
    """Grand Blue 102 p3: text written on the page ran over the panel border and the outline of the
    bubble beside it; the cleaning erased both lines and the two panels ran into each other."""

    TEXTS = ["I JUST", "KNOW IT'LL", "COME BACK", "TO BITE US"]

    def page(self, border=True, outline=True, border_end=None):
        image = np.full((400, 300, 3), 255, np.uint8)
        art = np.zeros((400, 300), np.uint8)
        if border:
            cv2.line(art, (149, 0), (149, 399 if border_end is None else border_end), 255, 3)
        if outline:
            cv2.ellipse(art, (330, 200), (150, 260), 0, 0, 360, 255, 2)
        letters = np.zeros((400, 300), np.uint8)
        boxes = TextBlockTest.lines(letters, self.TEXTS, 100, 150)
        image[(art > 0) | (letters > 0)] = 0
        # The cleaning mask covers the letters and the bits of line between them, as the detector's does.
        mask = cv2.dilate(letters, np.ones((11, 11), np.uint8))
        box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        return image, mask, art > 0, letters > 0, box

    def test_border_through_the_text_is_found(self):
        image, mask, _, _, box = self.page()
        lines = quality.through_lines(image, mask, box, 18)
        self.assertEqual(len(lines), 1, lines)
        (xa, ya), (xb, yb), thick, grey = lines[0]
        self.assertTrue(abs(xa - 149) <= 1 and abs(xb - 149) <= 1, lines)
        rows = np.nonzero((mask > 0).any(axis=1))[0]
        self.assertTrue(min(ya, yb) <= rows.min() and max(ya, yb) >= rows.max(), (lines, rows.min(), rows.max()))
        self.assertTrue(4 <= thick <= 6 and grey < 60, lines)  # cv2 draws thickness 3 five pixels wide

    def test_border_is_drawn_back_beside_the_new_letters(self):
        image, mask, _, _, box = self.page()
        lines = quality.through_lines(image, mask, box, 18)
        clean = image.copy()
        clean[mask > 0] = 255
        rendered = clean.copy()
        cv2.putText(rendered, "NOVO", (120, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        out = quality.redraw_lines(rendered, clean, mask, lines)
        changed = np.any(out != rendered, axis=2)
        self.assertTrue(changed[150:250, 147:152].mean() > 0.4)   # the border is back across the text
        self.assertFalse(changed[:, :140].any() or changed[:, 158:].any())
        letters = np.any(rendered != clean, axis=2)
        self.assertTrue(np.array_equal(out[letters], rendered[letters]))  # the new letters stay on top
        near = cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self.assertFalse((changed & near).any())  # with a little paper around them, as around the original letters
        self.assertFalse((changed & (mask == 0)).any())  # only where the cleaning erased
        widths = [int(changed[y].sum()) for y in range(150, 250) if changed[y].any()]
        self.assertTrue(widths and max(widths) <= 5, widths)  # as wide as the border, not wider

    def test_each_line_keeps_its_own_grey(self):
        page = np.full((200, 200, 3), 255, np.uint8)
        clean, mask = page.copy(), np.full((200, 200), 255, np.uint8)
        lines = [((50, 10), (50, 190), 3, 0), ((150, 10), (150, 190), 3, 120)]
        out = quality.redraw_lines(page, clean, mask, lines)
        self.assertEqual((int(out[100, 50, 0]), int(out[100, 150, 0])), (0, 120))

    def test_parallel_hatching_across_the_text_is_not_rebuilt(self):
        # Hatching under the text: strokes on each side, but offset, never one line carried across.
        image, mask, _, _, box = self.page(border=False, outline=False)
        for x in range(60, 260, 12):
            cv2.line(image, (x, 60), (x, 134), (0, 0, 0), 1)
            cv2.line(image, (x + 5, 226), (x + 5, 300), (0, 0, 0), 1)
        image[mask > 0] = np.where(image[mask > 0] == 0, 0, 255)
        self.assertEqual(quality.through_lines(image, mask, box, 18), [])

    def test_text_without_lines_is_untouched(self):
        image, mask, _, _, box = self.page(border=False, outline=False)
        self.assertEqual(quality.through_lines(image, mask, box, 18), [])

    def test_curved_outline_is_not_rebuilt(self):
        # A curve is not rebuilt under the letters: a straight line would cut through them.
        image, mask, _, _, box = self.page(border=False)
        self.assertEqual(quality.through_lines(image, mask, box, 18), [])

    def test_stroke_ending_inside_the_text_is_not_rebuilt(self):
        # A line that stops among the letters may be part of them: nothing to draw back.
        image, mask, _, _, box = self.page(outline=False, border_end=175)
        self.assertEqual(quality.through_lines(image, mask, box, 18), [])


def system_window(behind="art", colour=(30, 110, 230), frame=True, letters=(250, 250, 250), icons=False,
                  faint=(), frame_colour=(200, 235, 255)):
    """A system window of a game webtoon: light letters on a vivid, translucent colour in a light frame.

    The drawing shows through it and the light changes across it, so its margin fits no flat
    plane (the window read as art and stayed in English).  Returns (image, text mask, line
    quads, frame); with ``icons`` the window has its buttons in the top right corner, read by
    the OCR as one more line ("曰回").  The sides in ``faint`` ("top", "bottom", "left",
    "right") have their frame dimmed by a dark part of the drawing under the window.
    """
    image = noisy_art((700, 420)) if behind == "art" else page(size=(700, 420))
    x0, y0, x1, y1 = 80, 110, 620, 320
    ramp = np.linspace(0.75, 1.15, x1 - x0)[None, :, None]
    body = np.clip(np.asarray(colour, float) * ramp, 0, 255)
    image[y0:y1, x0:x1] = (0.8 * body + 0.2 * image[y0:y1, x0:x1]).astype(np.uint8)
    if frame:  # a double light line, as drawn
        cv2.rectangle(image, (x0, y0), (x1, y1), frame_colour, 2)
        cv2.rectangle(image, (x0 + 6, y0 + 6), (x1 - 6, y1 - 6), frame_colour, 2)
    for side in faint:  # the frame over a dark panel: a dim line, lighter than the window only here and there
        band = {"top": (slice(y0 - 2, y0 + 10), slice(x0 - 2, x1 + 3)),
                "bottom": (slice(y1 - 9, y1 + 3), slice(x0 - 2, x1 + 3)),
                "left": (slice(y0 - 2, y1 + 3), slice(x0 - 2, x0 + 10)),
                "right": (slice(y0 - 2, y1 + 3), slice(x1 - 9, x1 + 3))}[side]
        image[band] = (image[band] * 0.45).astype(np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    quads = []
    for text, x, y in (("[THE HELPER IS PREPARING", 120, 195), ("AN ULTIMATE SKILL!]", 175, 250)):
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, letters, 3, cv2.LINE_AA)
        cv2.putText(mask, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 3)
        quads.append(quad(x - 2, y - h - 3, x + w + 2, y + base))
    if icons:
        for k in range(3):
            cv2.rectangle(image, (540 + 18 * k, 126), (553 + 18 * k, 139), letters, 2)
        quads.insert(0, quad(536, 122, 594, 143))
    return image, mask, quads, (x0, y0, x1, y1)


def system_card(inside="tint", colour=(40, 120, 200), border=True, letters=(235, 245, 255)):
    """A system message lettered on a whole panel of one tint: light letters, no frame of a window.

    The panel is a black border on the paper of the page, filled with streaks of one hue (a glitch
    effect); its margin fits no flat plane, and it has no light frame, so it stayed in English
    (Manhwa teste p25, p26).  With ``inside="art"`` the panel holds a drawing of many colours.
    Returns (image, line quads, inside of the panel).
    """
    image = page(size=(700, 520))
    x0, y0, x1, y1 = 40, 60, 660, 460
    rng = np.random.default_rng(3)
    if inside == "tint":
        streaks = rng.uniform(0.35, 1.0, x1 - x0)[None, :, None] * rng.uniform(0.8, 1.1, (y1 - y0, 1, 1))
        image[y0:y1, x0:x1] = np.clip(np.asarray(colour, float) * streaks, 0, 255).astype(np.uint8)
    else:
        image[y0:y1, x0:x1] = noisy_art((x1 - x0, y1 - y0))
    if border:
        cv2.rectangle(image, (x0 - 4, y0 - 4), (x1 + 3, y1 + 3), (10, 10, 10), 5)
    quads = []
    for text, x, y in (("[THE CROWD OF STARS", 140, 230), ("IS WATCHING YOU.]", 160, 290)):
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, letters, 3, cv2.LINE_AA)
        quads.append(quad(x - 2, y - h - 3, x + w + 2, y + base))
    return image, quads, (x0, y0, x1 - 1, y1 - 1)


def glowing_bubble(behind="ink", glow=True):
    """Light letters with a warm glow in a black bubble on paper (``behind="art"``: on a dark drawing).

    The glow runs past the dilated detector mask into the margin classify_region samples, so the
    bubble read as art and stayed in English (Manhwa teste p29, p36, p37).  Returns (image, raw
    detector mask, line quads).
    """
    image = page(size=(700, 420))
    if behind == "ink":
        cv2.ellipse(image, (350, 210), (300, 170), 0, 0, 360, (5, 4, 2), -1)
    else:  # a dark drawing: strokes and patches all over
        image[:] = (noisy_art((700, 420)) * 0.35).astype(np.uint8)
    raw = np.zeros(image.shape[:2], np.uint8)
    quads, layer = [], np.zeros(image.shape[:2], np.uint8)
    for text, x, y in (("SINCE WHEN HAS THE", 150, 190), ("CENTER INTERFERED?", 150, 250)):
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.2, 3)
        cv2.putText(layer, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.2, 255, 3)
        quads.append(quad(x - 2, y - h - 3, x + w + 2, y + base))
    if glow:  # bright right around the strokes, a dim orange farther out
        base = cv2.dilate(layer, np.ones((9, 9), np.uint8))
        halo = ((cv2.GaussianBlur(base, (0, 0), 3).astype(float) / 255)[..., None] * np.array([200, 140, 50])
                + (cv2.GaussianBlur(base, (0, 0), 6).astype(float) / 255)[..., None] * np.array([130, 78, 16]))
        image[:] = np.clip(image + halo, 0, 255).astype(np.uint8)
    image[layer > 0] = (255, 236, 190)
    raw[layer > 0] = 255
    return image, raw, quads


class GlowingLettersTest(unittest.TestCase):
    """Light letters glowing in a dark bubble: interior, not art."""

    def test_glow_in_a_black_bubble_is_no_drawing(self):
        image, raw, quads = glowing_bubble()
        self.assertEqual(classify_region(image, raw, quads)["kind"], "art")  # the defect
        self.assertTrue(quality.glowing_letters(image, raw, quads))

    def test_neighbours_stay(self):
        # Light letters over a dark drawing stay art; a black bubble with no glow was interior already.
        image, raw, quads = glowing_bubble(behind="art")
        self.assertFalse(quality.glowing_letters(image, raw, quads))
        image, raw, quads = glowing_bubble(glow=False)
        self.assertEqual(classify_region(image, raw, quads)["kind"], "interior")
        # Dark letters on paper (the light ground of a bubble) are no glow either.
        image = page(size=(700, 420))
        write(image, "WHAT ON EARTH", (200, 200), (0, 0, 0), 1.2)
        raw = (image.min(axis=2) < 128).astype(np.uint8) * 255
        self.assertFalse(quality.glowing_letters(image, raw, [quad(195, 170, 470, 210)]))


class BubbleGlowTest(unittest.TestCase):
    """The glow of light letters in a black bubble stayed as a brown smear after the cleaning
    (Manhwa teste p30, p36: the shape of the old lines under the translation)."""

    def test_glow_joins_the_cleaning(self):
        image, raw, quads = glowing_bubble()
        tight = cv2.dilate(raw, np.ones((5, 5), np.uint8)) > 0  # the mask: the strokes, a little grown
        ground = (5, 4, 2)
        extra = quality.bubble_glow(image, tight, quads, ground, 30)
        smear = (cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(int) >= 4 + 12) & ~tight
        smear &= cv2.dilate(raw, np.ones((31, 31), np.uint8)) > 0  # the glow of the letters
        self.assertGreater(np.mean(extra[smear]), 0.9)

    def test_outline_and_paper_stay(self):
        # Letters glowing right by the edge of the bubble: the paper past it is no glow.
        image, raw, quads = glowing_bubble()
        cv2.ellipse(image, (350, 210), (300, 170), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(image, (350, 205), (260, 70), 0, 0, 360, (5, 4, 2), -1)  # a narrow bubble round the lines
        glowing = image.copy()
        image2, raw2, _ = glowing_bubble()
        keep = cv2.dilate(raw2, np.ones((25, 25), np.uint8)) > 0
        glowing[keep] = image2[keep]  # the letters and their glow, cut by the narrow bubble
        inside = np.zeros(image.shape[:2], np.uint8)
        cv2.ellipse(inside, (350, 205), (260, 70), 0, 0, 360, 1, -1)
        glowing[(inside == 0) & keep] = 255
        tight = cv2.dilate(raw2, np.ones((5, 5), np.uint8)) > 0
        extra = quality.bubble_glow(glowing, tight, quads, (5, 4, 2), 30)
        self.assertFalse((extra & (inside == 0)).any())


def tilted(image, quads, degrees):
    """``image`` and its line quads turned ``degrees`` counter-clockwise about the centre of the text."""
    points = np.concatenate([np.asarray(q, np.float32).reshape(4, 2) for q in quads])
    turn = cv2.getRotationMatrix2D(tuple(float(v) for v in points.mean(axis=0)), degrees, 1.0)
    h, w = image.shape[:2]
    out = cv2.warpAffine(image, turn, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, [cv2.transform(np.asarray(q, np.float32).reshape(-1, 1, 2), turn).reshape(4, 2) for q in quads], turn


class TiltedWindowTest(unittest.TestCase):
    """A system window drawn tilted in the panel stayed in English (Manhwa teste p73): its frame
    runs across the rows and columns the frame is looked for in."""

    def test_tilted_window_is_found_with_its_turned_frame(self):
        image, mask, quads, (x0, y0, x1, y1) = system_window()
        turned, tquads, turn = tilted(image, quads, 12)
        self.assertIsNone(quality.system_window(turned, tquads))  # the defect
        window = quality.tilted_window(turned, tquads)
        self.assertIsNotNone(window)
        self.assertAlmostEqual(window["angle"], -12, delta=1.5)
        corners = cv2.transform(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2), turn).reshape(4, 2)
        poly = np.asarray(window["poly"], float)
        self.assertLess(np.abs(poly - corners).max(), 14, (poly, corners))  # inside the turned frame
        self.assertTrue(20 <= window["letters"] <= 30, window)

    def test_neighbours_are_no_tilted_window(self):
        # A turned sky with white letters and no frame stays art; a straight window is system_window's.
        image, mask, quads, _ = system_window(frame=False)
        turned, tquads, _ = tilted(image, quads, 12)
        self.assertIsNone(quality.tilted_window(turned, tquads))
        image, mask, quads, _ = system_window()
        self.assertIsNone(quality.tilted_window(image, quads))


class WindowGlowTest(unittest.TestCase):
    """The glow of the letters of a window runs past the cleaning mask and stayed as a smear
    (Manhwa teste p25: the tip of an italic "J" left by the cleaning, which also narrowed the room
    of the translation to four short lines)."""

    def glowing(self):
        image, mask, quads, frame = system_window(icons=True)
        window = quality.system_window(image, quads)
        quads = quads[1:]  # the buttons left the region (engine_compat.drop_window_buttons)
        layer = np.zeros(image.shape[:2], np.uint8)
        for text, x, y in (("[THE HELPER IS PREPARING", 120, 195), ("AN ULTIMATE SKILL!]", 175, 250)):
            cv2.putText(layer, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 9)
        glow = cv2.GaussianBlur(layer, (0, 0), 4).astype(float) / 255
        glowing = np.clip(image + glow[..., None] * 140, 0, 255).astype(np.uint8)
        tight = mask > 0  # the cleaning mask: the strokes, not their light
        return glowing, tight, window, glow, quads

    def test_glow_touching_the_letters_joins_the_cleaning(self):
        image, tight, window, glow, quads = self.glowing()
        extra = quality.window_glow(image, tight, window, quads)
        bright = (glow > 0.3) & ~tight  # the halo that shows
        self.assertGreater(np.mean(extra[bright]), 0.9)

    def test_buttons_frame_and_far_light_stay(self):
        image, tight, window, glow, quads = self.glowing()
        cv2.circle(image, (580, 290), 9, (250, 250, 250), -1)  # a light spark far from the letters
        # The engine's mask runs onto a button (Manhwa teste p98: its "-" went with the glow).
        tight = tight.copy()
        tight[124:132, 538:546] = True
        extra = quality.window_glow(image, tight, window, quads)
        rx0, ry0, rx1, ry1 = window["rect"]
        self.assertFalse(extra[:ry0].any() or extra[ry1 + 1:].any() or extra[:, :rx0].any() or extra[:, rx1 + 1:].any())
        self.assertFalse(extra[118:148, 532:600].any())  # the buttons in the corner
        self.assertFalse(extra[278:302, 568:592].any())  # the spark


class SystemCardTest(unittest.TestCase):
    """A system message on a whole panel of one tint: translated in the room of its panel, as a window."""

    def test_card_is_found_with_its_panel_and_letters(self):
        image, quads, (x0, y0, x1, y1) = system_card()
        self.assertIsNone(quality.system_window(image, quads))  # the defect: no frame of a window
        card = quality.system_card(image, quads)
        self.assertIsNotNone(card)
        rx0, ry0, rx1, ry1 = card["rect"]
        self.assertTrue(abs(rx0 - x0) <= 6 and abs(ry0 - y0) <= 6 and abs(rx1 - x1) <= 6 and abs(ry1 - y1) <= 6, card)
        self.assertGreaterEqual(min(card["fg"]), 220)  # light letters
        self.assertGreater(card["body"][2], card["body"][0] + 60)  # on blue
        self.assertTrue(24 <= card["letters"] <= 34, card)

    def test_card_cut_by_the_end_of_the_slice_is_found(self):
        # The panel runs on into the next slice: the end of the image closes it.
        image, quads, _ = system_card()
        self.assertIsNotNone(quality.system_card(image[:420], quads))

    def test_neighbours_are_no_card(self):
        # A drawing of many colours in the panel, the same tint with no border (a sky), a grey panel
        # (black and white), and the vivid window drawn over the drawing keep their own path.
        for kwargs in ({"inside": "art"}, {"border": False}, {"colour": (128, 128, 128)}):
            image, quads, _ = system_card(**kwargs)
            self.assertIsNone(quality.system_card(image, quads), kwargs)
        image, mask, quads, _ = system_window(frame=False)
        self.assertIsNone(quality.system_card(image, quads))


def dark_blob(letters=(250, 250, 250), ground=(30, 32, 36), paper=(255, 255, 255)):
    """A shout in a blot of ink: bold light letters in a dark blot of halftone with a ragged edge, on paper.

    The halftone and the ragged edge leave no flat patch around the letters, so the room for the
    translation was a sliver of it, or none (Manhwa teste p3, p10, p20, p62, p69: letters at half
    the original size, or the engine's Arial).  Returns (image, cleaned image, line quads, blot mask).
    """
    image = page(paper, size=(700, 460))
    blot = np.zeros(image.shape[:2], np.uint8)
    cv2.ellipse(blot, (350, 230), (250, 150), 0, 0, 360, 1, -1)
    rng = np.random.default_rng(7)
    for angle in np.linspace(0, 2 * np.pi, 28, endpoint=False):  # the ragged edge
        r = rng.uniform(0.85, 1.1)
        cx, cy = 350 + 250 * r * np.cos(angle), 230 + 150 * r * np.sin(angle)
        cv2.circle(blot, (int(cx), int(cy)), int(rng.uniform(14, 34)), 1, -1)
    # The halftone: dots of uneven size and grey all over the ink.
    grain = np.asarray(ground, int) + rng.integers(-25, 40, image.shape[:2])[..., None]
    image[blot > 0] = np.clip(grain, 0, 255).astype(np.uint8)[blot > 0]
    clean = image.copy()
    quads = []
    for text, x, y in (("BRACE YOURSELF,", 205, 210), ("WE'RE READY!", 235, 270)):
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.2, 5)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.2, letters, 5, cv2.LINE_AA)
        quads.append(quad(x - 3, y - h - 4, x + w + 3, y + base))
    return image, clean, quads, blot > 0


class SystemWindowTest(unittest.TestCase):
    """The blue system windows of a game webtoon: art in classify_region, translated as "janela"."""

    def test_window_over_the_drawing_is_found_with_its_frame_and_letters(self):
        image, mask, quads, (x0, y0, x1, y1) = system_window()
        self.assertEqual(classify_region(image, mask, quads)["kind"], "art")  # the defect
        window = quality.system_window(image, quads)
        self.assertIsNotNone(window)
        rx0, ry0, rx1, ry1 = window["rect"]
        # Inside the inner line of the frame, and around the text.
        self.assertTrue(x0 + 6 < rx0 <= x0 + 10 and x1 - 10 <= rx1 < x1 - 6, window)
        self.assertTrue(y0 + 6 < ry0 <= y0 + 10 and y1 - 10 <= ry1 < y1 - 6, window)
        self.assertGreaterEqual(min(window["fg"]), 225)  # white letters
        self.assertGreater(window["body"][2], window["body"][0] + 80)  # on blue
        self.assertTrue(20 <= window["letters"] <= 30, window)  # the capitals of the Hershey font at 1.1

    def test_window_on_white_paper_is_found(self):
        image, mask, quads, _ = system_window(behind="paper")
        self.assertIsNotNone(quality.system_window(image, quads))

    def test_window_with_one_side_over_a_dark_panel_is_found(self):
        # The window overlaps the dark panel under it: the frame on that side is too dim to be
        # found, and the window stayed in English (Manhwa teste p95, p97).  The lost side is put as
        # far from the text as the opposite one.
        for side in ("bottom", "top", "left", "right"):
            image, mask, quads, (x0, y0, x1, y1) = system_window(faint=(side,))
            window = quality.system_window(image, quads)
            self.assertIsNotNone(window, side)
            rx0, ry0, rx1, ry1 = window["rect"]
            tx0, ty0 = min(q[0][0] for q in quads), quads[0][0][1]
            tx1, ty1 = max(q[1][0] for q in quads), quads[-1][2][1]
            self.assertTrue(rx0 < tx0 and tx1 < rx1 and ry0 < ty0 and ty1 < ry1, (side, window))
            # The inner line of the frame is 8 px in, and the text of this window is 12 px (across
            # 15 px) off its centre: the mirrored side is that much off the frame.
            self.assertTrue(abs(rx0 - x0) <= 40 and abs(rx1 - x1) <= 40, (side, window))
            self.assertTrue(abs(ry0 - y0) <= 22 and abs(ry1 - y1) <= 22, (side, window))
            if side in ("top", "bottom"):
                self.assertLessEqual(abs((ty0 - ry0) - (ry1 - ty1)), 2, (side, window))
            else:
                self.assertLessEqual(abs((tx0 - rx0) - (rx1 - tx1)), 2, (side, window))

    def test_light_window_with_a_dim_frame_is_found(self):
        # A light, translucent window over paper: its frame is about 50 (grey) above the window, not
        # 60 (Manhwa teste p73, p95).
        image, mask, quads, _ = system_window(behind="paper", colour=(50, 150, 240), frame_colour=(160, 205, 245))
        self.assertIsNotNone(quality.system_window(image, quads))

    def test_frame_on_two_sides_is_no_window(self):
        # Two light lines across a vivid drawing (a thin gutter above and below the text) are no frame.
        for sides in (("top", "bottom"), ("left", "right"), ("top", "left")):
            image, mask, quads, _ = system_window(faint=sides)
            self.assertIsNone(quality.system_window(image, quads), sides)

    def test_red_window_is_found_across_the_end_of_the_hue_circle(self):
        image, mask, quads, _ = system_window(colour=(225, 30, 60))
        self.assertIsNotNone(quality.system_window(image, quads))

    def test_neighbours_are_no_window(self):
        # A vivid sky with white letters and no frame stays art; a black narration box with a white
        # frame, dark letters on a blue box and a white bubble keep their own path.
        for kwargs in ({"frame": False}, {"colour": (25, 25, 25)}, {"letters": (10, 20, 40)}):
            image, mask, quads, _ = system_window(**kwargs)
            self.assertIsNone(quality.system_window(image, quads), kwargs)
        image = page()
        bubble(image, (200, 150), (150, 90), (255, 255, 255))
        write(image, "NO WAY!", (140, 160), (0, 0, 0))
        self.assertIsNone(quality.system_window(image, [quad(138, 135, 262, 166)]))

    def test_coloured_bubbles_on_paper_are_no_window(self):
        # A vivid caption box and a vivid bubble with white letters on paper: the paper around them
        # is light all the way, not a thin line of a frame with the window's colour past it.
        for shape in ("box", "bubble"):
            image = page(size=(700, 420))
            if shape == "box":
                cv2.rectangle(image, (150, 120), (550, 300), (120, 40, 170), -1)
            else:
                cv2.ellipse(image, (350, 210), (240, 120), 0, 0, 360, (220, 30, 40), -1)
            write(image, "MEANWHILE, IN", (230, 200), (250, 250, 250))
            write(image, "THE CAPITAL...", (230, 250), (250, 250, 250))
            quads = [quad(225, 170, 470, 206), quad(225, 220, 470, 256)]
            self.assertIsNone(quality.system_window(image, quads), shape)

    def run_merge(self, image, mask, quads, texts):
        import asyncio
        from types import SimpleNamespace
        from engine_compat import classify_regions
        region = SimpleNamespace(lines=np.array(quads), texts=list(texts), text=" ".join(texts))
        async def merge(self, config, ctx):
            return [region]
        ctx = SimpleNamespace(img_rgb=image, mask_raw=mask)
        config = SimpleNamespace(ocr=SimpleNamespace(ignore_bubble=8))
        return asyncio.run(classify_regions(merge)(None, config, ctx)), ctx

    def test_window_is_kept_for_translation_without_its_buttons(self):
        image, mask, quads, _ = system_window(icons=True)
        texts = ["曰回", "[THE HELPER IS PREPARING", "AN ULTIMATE SKILL!]"]
        kept, ctx = self.run_merge(image, mask, quads, texts)
        self.assertEqual(len(kept), 1)
        self.assertEqual(ctx.mangalate_preserved, [])
        region = kept[0]
        self.assertEqual(region.mangalate_background["kind"], "janela")
        # The buttons are part of the window, not of the speech: neither translated nor cleaned.
        self.assertEqual(region.text, "[THE HELPER IS PREPARING AN ULTIMATE SKILL!]")
        self.assertEqual(len(region.lines), 2)

    def test_a_line_of_exclamation_marks_stays_with_the_speech(self):
        from types import SimpleNamespace
        from engine_compat import drop_window_buttons
        quads = [quad(536, 122, 594, 143), quad(120, 170, 500, 200), quad(270, 220, 330, 250)]
        region = SimpleNamespace(lines=np.array(quads), texts=["曰回", "[THE HELPER IS HERE", "!!]"])
        drop_window_buttons(region)
        self.assertEqual(region.texts, ["[THE HELPER IS HERE", "!!]"])
        region = SimpleNamespace(lines=np.array(quads), texts=["曰回", "[THE HELPER IS HERE", "!!"])
        drop_window_buttons(region)
        self.assertEqual(region.text, "[THE HELPER IS HERE !!")

    def test_window_cleaning_stays_inside_its_frame(self):
        from types import SimpleNamespace
        image, mask, quads, (x0, y0, x1, y1) = system_window()
        window = quality.system_window(image, quads)
        raw = np.zeros_like(mask)
        raw[y0 - 10:y1 + 10, x0 - 10:x1 + 10] = 255  # a mask that runs over the frame
        lines = np.array(quads)
        region = SimpleNamespace(lines=lines, xyxy=(int(lines[..., 0].min()), int(lines[..., 1].min()),
                                                    int(lines[..., 0].max()), int(lines[..., 1].max())),
                                 font_size=30, mangalate_background={"kind": "janela"}, mangalate_window=window)
        cleaned = BackgroundTest.refine_mask(image, raw, [region])
        rx0, ry0, rx1, ry1 = window["rect"]
        self.assertTrue(cleaned[200, 300])  # the letters
        self.assertFalse(cleaned[:ry0, :].any() or cleaned[ry1 + 1:, :].any())  # the frame and the drawing
        self.assertFalse(cleaned[:, :rx0].any() or cleaned[:, rx1 + 1:].any())


class LightOnDarkTest(unittest.TestCase):
    """Light letters on a dark ground: their size and colour are measured before the cleaning."""

    def test_letters_in_a_blot_of_ink_are_measured(self):
        image, _, quads, _ = dark_blob()
        found = quality.light_on_dark(image, quads)
        self.assertIsNotNone(found)
        # The capitals of the Hershey duplex font at 1.2, thickness 5: 24 px.
        self.assertTrue(22 <= found["letters"] <= 27, found)
        self.assertGreaterEqual(min(found["fg"]), 225)
        self.assertLessEqual(max(found["ground"]), 90)

    def test_dark_letters_and_light_grounds_are_not_measured(self):
        image = page()
        bubble(image, (200, 150), (150, 90), (255, 255, 255))
        write(image, "NO WAY!", (140, 160), (0, 0, 0))
        self.assertIsNone(quality.light_on_dark(image, [quad(138, 135, 262, 166)]))
        image, _, quads, _ = system_window()  # light letters on a vivid colour, not dark
        self.assertIsNone(quality.light_on_dark(image, quads))
        image, _, quads, _ = dark_blob(letters=(60, 60, 60))  # letters barely lighter than the ink
        self.assertIsNone(quality.light_on_dark(image, quads))

    def test_small_white_bubble_in_a_dark_panel_is_not_measured(self):
        # The ring around the lines falls half out of a tight bubble onto the dark panel; the paper
        # between the letters is no light letter.
        image = page((20, 22, 26), size=(500, 300))
        cv2.ellipse(image, (250, 150), (120, 40), 0, 0, 360, (255, 255, 255), -1)
        write(image, "NO WAY!", (190, 162), (0, 0, 0))
        self.assertIsNone(quality.light_on_dark(image, [quad(186, 136, 314, 168)]))


class MissedLinesTest(unittest.TestCase):
    """Manga teste 2 p7: CTD's mask had no pixel on the bubble "HALF / PRICE" nor on "HELL?"."""

    def test_a_line_the_first_mask_left_out_is_added(self):
        gray = np.full((200, 400), 255, np.uint8)
        cv2.putText(gray, "OH", (100, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        cv2.putText(gray, "REALLY?", (100, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        cv2.putText(gray, "SALE", (280, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        mask = np.zeros_like(gray)
        mask[18:45, 95:180] = 255  # the first detector masked only "OH"
        second = [(95, 18, 180, 45), (95, 58, 190, 85), (275, 18, 350, 45), (20, 150, 60, 180)]
        # "OH" stays with the first detector, and a box over blank paper is nothing.
        self.assertEqual(quality.missed_lines(second, mask, gray), [1, 2])


class SidewaysTest(unittest.TestCase):
    """Text written turned a quarter: margin labels and capitals stacked one per row (Manga teste 2
    p2, p3, p8).  The engine read vertical boxes one way only and cut them into loose letters."""

    def page(self, word, way):
        """A white page with ``word`` written left to right, turned so it runs up ('cw') or down."""
        flat = np.full((60, 400, 3), 255, np.uint8)
        cv2.putText(flat, word, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
        turn = cv2.ROTATE_90_COUNTERCLOCKWISE if way == "cw" else cv2.ROTATE_90_CLOCKWISE
        return flat, cv2.rotate(flat, turn)

    def test_turned_page_reads_left_to_right_and_boxes_come_back(self):
        from quality import turn_page, turn_box, unturn_box
        for way in ("cw", "ccw"):
            flat, page = self.page("LABEL", way)
            self.assertTrue(np.array_equal(turn_page(page, way), flat))
            box = (12, 30, 40, 300)
            turned = turn_box(box, way, page.shape)
            self.assertGreater(turned[2] - turned[0], turned[3] - turned[1])  # a line lying down
            self.assertEqual(unturn_box(turned, way, page.shape), box)

    def test_stacked_capitals_are_laid_in_a_row(self):
        from quality import stacked_row
        gray = np.full((400, 60), 255, np.uint8)
        tops = [20, 60, 100, 200, 240]  # two words: a wide gap after the third letter
        for top in tops:
            cv2.putText(gray, "M", (12, top + 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 3)
        row = stacked_row(gray, (0, 0, 60, 400))
        self.assertIsNotNone(row)
        self.assertGreater(row.shape[1], 3 * row.shape[0])
        cols = (row < 128).any(axis=0)
        gaps = [len(g) for g in "".join("1" if c else "0" for c in cols).strip("0").split("1") if g]
        self.assertEqual(len(gaps), 4)
        self.assertGreater(max(gaps), 2 * sorted(gaps)[0])  # the space between the words
        # One piece of ink is not a stack.
        lone = np.full((100, 60), 255, np.uint8)
        cv2.rectangle(lone, (20, 10), (40, 90), 0, -1)
        self.assertIsNone(stacked_row(lone, (0, 0, 60, 100)))

    def test_letters_of_a_tall_column_are_not_added_as_lines(self):
        from quality import letters_of_columns
        column = (20, 100, 44, 900)
        repaired = [((22, 120, 42, 140), None), ((22, 150, 42, 170), None),  # its letters
                    ((300, 120, 500, 140), None),                           # a real orphan line
                    ((22, 120, 42, 140), 0)]                                # a detector line stays
        kept = letters_of_columns(repaired, [column])
        self.assertEqual(kept, [((300, 120, 500, 140), None), ((22, 120, 42, 140), 0)])
        # A short vertical box (a word turned in a bubble, about square) keeps what was added in it.
        self.assertEqual(len(letters_of_columns(repaired, [(20, 100, 44, 130)])), 4)

    def run_ocr(self, page, lines, engine_reads):
        import asyncio
        import types
        from types import SimpleNamespace
        from engine_compat import rescue_ocr
        marker = page.copy()
        async def dispatch(name, image, textlines, config, device, verbose):
            # Reads "LABEL" surely only on the page turned so the word lies left to right.
            from quality import turn_page
            for line in textlines:
                ok = image.shape == flat.shape and np.array_equal(image, flat)
                line.text, line.prob = ("LABEL", 0.9) if ok else ("XQZ", 0.05)
            return list(textlines)
        flat = self.flat
        module = types.ModuleType("manga_translator.ocr")
        module.dispatch = dispatch
        async def original(self, config, ctx):
            for line, (text, prob) in zip(ctx.textlines, engine_reads):
                line.text, line.prob = text, prob
            return [line for line, (text, prob) in zip(ctx.textlines, engine_reads) if prob >= 0.2]
        ocr_config = SimpleNamespace(ocr="48px", prob=None, model_copy=lambda deep: SimpleNamespace(ocr="48px", prob=None))
        config = SimpleNamespace(ocr=ocr_config, render=SimpleNamespace(font_color_fg=None, font_color_bg=None))
        ctx = SimpleNamespace(textlines=lines, img_rgb=marker)
        translator = SimpleNamespace(device="cpu", verbose=False)
        saved = sys.modules.get("manga_translator.ocr")
        sys.modules["manga_translator.ocr"] = module
        try:
            result = asyncio.run(rescue_ocr(original)(translator, config, ctx))
        finally:
            if saved is None:
                sys.modules.pop("manga_translator.ocr", None)
            else:
                sys.modules["manga_translator.ocr"] = saved
        return result, ctx

    class Line:
        def __init__(self, box, direction):
            self.pts, self.text, self.prob, self.direction = np.asarray(quad(*box)), "", 0.0, direction

    def test_line_running_up_the_page_is_read_turned(self):
        import sys as _sys
        if "manga_translator.utils" not in _sys.modules:
            import types
            utils = types.ModuleType("manga_translator.utils")
            class Quadrilateral:
                def __init__(self, pts, text, prob):
                    self.pts, self.text, self.prob = np.asarray(pts), text, prob
            utils.Quadrilateral = Quadrilateral
            _sys.modules["manga_translator.utils"] = utils
            self.addCleanup(_sys.modules.pop, "manga_translator.utils", None)
        self.flat, page = self.page("LABEL", "cw")
        line = self.Line((5, 150, 58, 395), "v")
        # The engine read it lying the wrong way, under its bar: dropped.
        result, ctx = self.run_ocr(page, [line], [("HI HI 03d", 0.1)])
        self.assertEqual([l.text for l in result], ["LABEL"])
        self.assertEqual(list(ctx.mangalate_turns.values()), ["cw"])
        # A line running down: read the other way; the engine's own surer reading of it stays.
        self.flat, page = self.page("LABEL", "ccw")
        line = self.Line((5, 5, 58, 250), "v")
        result, ctx = self.run_ocr(page, [line], [("LABEL", 0.9)])
        self.assertEqual(list(ctx.mangalate_turns.values()), ["ccw"])
        # A horizontal line is never read turned.
        self.flat, page = self.page("LABEL", "cw")
        flat_line = self.Line((10, 10, 300, 40), "h")
        result, ctx = self.run_ocr(page, [flat_line], [("WORDS", 0.9)])
        self.assertEqual(ctx.mangalate_turns, {})

    def test_block_of_lines_running_up_is_read_left_to_right(self):
        from engine_compat import mark_turned
        from types import SimpleNamespace
        left, right = quad(10, 100, 30, 400), quad(40, 100, 60, 400)
        region = SimpleNamespace(lines=np.asarray([right, left]), texts=["SECOND", "FIRST"], text="SECOND FIRST")
        from engine_compat import _box_key
        mark_turned([region], {_box_key(left): "cw", _box_key(right): "cw"})
        self.assertEqual(region.mangalate_turn, "cw")
        self.assertEqual(region.text, "FIRST SECOND")
        # Lines read different ways are not a turned block.
        other = SimpleNamespace(lines=np.asarray([right, left]), texts=["A", "B"], text="A B")
        mark_turned([other], {_box_key(left): "cw", _box_key(right): "ccw"})
        self.assertIsNone(other.mangalate_turn)


class SizeCutTest(unittest.TestCase):
    """Manga teste 2 p2: a small aside in a lobe beside big letters, under one detector box, was
    read and translated as one speech."""

    def line(self, words):
        gray = np.full((80, 600), 255, np.uint8)
        x = 10
        for text, scale, gap in words:
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
            cv2.putText(gray, text, (x, 65), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, 3)
            x += w + gap
        return gray, (5, 10, x, 72)

    def test_big_and_small_words_side_by_side_are_cut(self):
        from quality import size_cuts
        gray, box = self.line([("LOOK AT", 1.6, 40), ("WELL,", 0.6, 0)])
        cuts = size_cuts(gray, [box])
        self.assertEqual(len(cuts.get(0, [])), 2)
        big, small = cuts[0]
        self.assertLess(big[2], small[0])
        self.assertLess(small[3] - small[1], 0.6 * (big[3] - big[1]))  # as tall as its own letters

    def test_line_of_the_small_speech_poking_out_of_the_box_is_kept(self):
        from quality import size_cuts
        # A short word over the small line, half above the box: it is a line of the small speech, not left out.
        gray, box = self.line([("LOOK AT", 1.6, 40), ("WELL,", 0.6, 0)])
        gray = np.vstack([np.full((40, gray.shape[1]), 255, np.uint8), gray])
        box = (box[0], box[1] + 40, box[2], box[3] + 40)
        small_x = box[2] - 70
        cv2.putText(gray, "SO", (small_x, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 3)
        box = (box[0], 50, box[2], box[3])   # the box starts inside "SO"
        cuts = size_cuts(gray, [box])
        self.assertEqual(len(cuts.get(0, [])), 3, cuts)
        upper = cuts[0][1]
        top = int(np.flatnonzero((gray[:, small_x:small_x + 30] < 128).any(axis=1))[0])
        self.assertLessEqual(upper[1], top)   # all of the word, above the box
        self.assertLess(upper[3], cuts[0][2][1] + 3)
        # A word of another box there stays that box's.
        self.assertEqual(len(size_cuts(gray, [box, (small_x - 5, 35, small_x + 40, 62)])[0]), 2)

    def test_one_speech_is_not_cut(self):
        from quality import size_cuts
        # Same letters with ordinary word spaces; a big word with a comma; mixed case.
        for words in ([("WE ARE", 1.0, 14), ("HERE", 1.0, 0)],
                      [("WHAT", 1.6, 4), (",", 1.6, 0)],
                      [("Hello", 1.0, 16), ("world", 1.0, 0)],
                      [("LOOK AT", 1.6, 8), ("WELL,", 0.6, 0)]):  # too close: one line
            gray, box = self.line(words)
            self.assertEqual(size_cuts(gray, [box]), {}, words)


class SidewaysBlockTest(unittest.TestCase):
    """Manga teste 2 p4, p6: a note of two or three lines down the margin, its detector boxes
    overlapping; each was read alone and came out as slices of its neighbours."""

    def test_columns_side_by_side_are_one_block(self):
        from quality import sideways_blocks
        boxes = [(30, 300, 50, 780), (42, 320, 66, 690), (62, 390, 78, 630),  # one note
                 (500, 100, 520, 600)]                                     # another, far off
        blocks = sideways_blocks(boxes)
        self.assertEqual(blocks, [((30, 300, 78, 780), [0, 1, 2]), ((500, 100, 520, 600), [3])])
        # Columns one above the other are not side by side.
        self.assertEqual(len(sideways_blocks([(10, 0, 30, 300), (10, 320, 30, 600)])), 2)

    def test_block_reaches_the_word_its_boxes_stopped_short_of(self):
        # Manga teste 2 p4: the boxes of a margin note stopped a word short of the top of its
        # longest line, under a framed portrait; that word stayed in English over the translation.
        from quality import reach_letters
        line = np.full((40, 420), 255, np.uint8)
        cv2.putText(line, "ONE LONG LINE OF TEXT", (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        column = cv2.rotate(line, cv2.ROTATE_90_COUNTERCLOCKWISE)  # runs up the page, 40 wide
        gray = np.full((700, 200), 255, np.uint8)
        gray[150:570, 60:100] = column
        ink = np.flatnonzero((gray[:, 60:100] < 128).any(axis=1))
        top, bottom = int(ink[0]), int(ink[-1]) + 1
        # The box starts inside the last word, the end of the line, at the top.
        piece = np.flatnonzero((gray[top:top + 60, 60:100] < 128).any(axis=1))
        cut = top + int(piece[len(piece) // 2])
        grown = reach_letters(gray, (60, cut, 100, bottom), 30)
        self.assertLessEqual(grown[1], top + 1)
        self.assertEqual((grown[0], grown[2], grown[3]), (60, 100, bottom))
        # A frame across the column just above the word stops it: the drawing past the frame,
        # letter-sized too, is no part of the line.
        framed = gray.copy()
        framed[top - 9:top - 6, 30:130] = 0
        framed[top - 40:top - 6, 30:33] = 0
        framed[top - 24:top - 13, 75:86] = 0
        self.assertEqual(reach_letters(framed, (60, cut, 100, bottom), 30)[1], top)
        # Manga teste 2 p6: the frame of the portrait was a thin grey line, lighter than ink; past
        # it the drawing joined the note, its two lines read as one and the note stayed in English.
        grey = gray.copy()
        grey[top - 9:top - 7, 30:130] = 170
        grey[top - 24:top - 13, 75:86] = 0
        self.assertEqual(reach_letters(grey, (60, cut, 100, bottom), 30)[1], top)

    def test_block_that_stops_between_words_or_on_the_drawing_stays(self):
        from quality import reach_letters
        gray = np.full((700, 200), 255, np.uint8)
        for y in range(300, 590, 25):
            gray[y:y + 20, 70:90] = 0                   # the block's own letters
        cv2.circle(gray, (80, 285), 9, 0, -1)          # a sign just above it, a gap away
        self.assertEqual(reach_letters(gray, (60, 300, 100, 600), 30), (60, 300, 100, 600))
        # A letter cut by the box end, but the column runs onto a grey drawing: no paper past it.
        grey = np.full((700, 200), 160, np.uint8)
        for y in range(250, 590, 25):
            grey[y:y + 20, 70:90] = 0
        self.assertEqual(reach_letters(grey, (60, 310, 100, 600), 30), (60, 310, 100, 600))
        # The same on paper goes on.
        grey[grey == 160] = 255
        self.assertEqual(reach_letters(grey, (60, 310, 100, 600), 30)[1], 250)

    def test_turned_block_is_read_line_by_line(self):
        from quality import turned_rows
        gray = np.full((120, 600), 255, np.uint8)
        for k, text in enumerate(("FIRST LINE OF THE NOTE", "SECOND LINE")):
            cv2.putText(gray, text, (10, 40 + k * 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
        rows = turned_rows(gray, (0, 0, 600, 120))
        self.assertEqual(len(rows), 2)
        self.assertLess(rows[0][3], rows[1][1] + 2)
        self.assertGreater(rows[0][2] - rows[0][0], rows[1][2] - rows[1][0])  # each as wide as its letters

    def test_narrow_bubble_of_short_lines_is_no_turned_line(self):
        # Manga teste 2 p4: five short lines in a narrow bubble, a detector box twice as tall
        # as wide over it; taken for a turned line, its lines were dropped as its letters.
        from quality import tall_box
        self.assertFalse(tall_box((300, 1000, 360, 1122)))
        self.assertTrue(tall_box((100, 200, 126, 310)))  # one turned word in the panel


class WallBetweenTest(unittest.TestCase):
    def test_word_past_the_frame_of_a_caption_is_not_its_line(self):
        # Manga teste 2 p11: "IT" outside a caption box was joined to "GETTING" inside it.
        from quality import _wall_between
        gray = np.full((60, 300), 255, np.uint8)
        gray[:, 150:153] = 0  # the frame
        self.assertTrue(_wall_between(gray, (10, 20, 140, 45), (160, 20, 200, 45)))
        # Paper between two words of a line, or a comma, is no wall.
        gray2 = np.full((60, 300), 255, np.uint8)
        gray2[38:46, 150:153] = 0
        self.assertFalse(_wall_between(gray2, (10, 20, 140, 45), (160, 20, 200, 45)))

    def test_frame_inside_a_box_that_starts_on_the_line(self):
        # Manga teste 2 p11 again: the last letter of "GETTING" overhung its box by a few pixels and
        # was taken into the box of "IT", which then started on it, and the frame between them was
        # never looked at.  A stroke that runs well above and below the row is still a wall.
        from quality import _wall_between
        gray = np.full((80, 300), 255, np.uint8)
        gray[:, 150:153] = 0  # the frame
        gray[22:44, 160:166] = 0  # an "I" past it
        self.assertTrue(_wall_between(gray, (10, 20, 140, 45), (137, 20, 200, 45)))
        # Letters a row tall in the rest of the line, even an "I", are no wall.
        plain = np.full((80, 300), 255, np.uint8)
        plain[21:45, 145:151] = 0  # an "I" at the start of the rest of the line
        plain[21:45, 160:180] = 0
        self.assertFalse(_wall_between(plain, (10, 20, 140, 45), (137, 20, 200, 45)))


class StrayKanaTest(unittest.TestCase):
    def test_one_kana_between_latin_letters_is_a_dash(self):
        # Manga teste 2 p2: a word cut by a dash, its "I-" read as a kana, was taken for a Japanese
        # sound effect.
        from quality import stray_cjk
        from engine_compat import is_sound_effect
        self.assertEqual(stray_cjk("HE\u30c8HELLO THERE"), "HEI- HELLO THERE")  # the kana is an "I" and a dash
        self.assertEqual(stray_cjk("STO\u3042 NOW"), "STO- NOW")
        self.assertFalse(is_sound_effect("HE\u30c8HELLO THERE"))
        # Real kana stays: an effect joined to a word, or Japanese alone.
        self.assertEqual(stray_cjk("BOB\u3075\u3002\u304b"), "BOB\u3075\u3002\u304b")
        self.assertTrue(is_sound_effect("BOB\u3075\u3002\u304b"))
        self.assertEqual(stray_cjk("\u751f\u5f92\u4f1a"), "\u751f\u5f92\u4f1a")


class ChapterHeadingTest(unittest.TestCase):
    def test_heading_without_credits_is_a_heading(self):
        # Manga teste 2 p3: a chapter number and its title in a bubble stayed in English.
        from engine_compat import chapter_heading, is_credit
        self.assertTrue(chapter_heading("CHAPTER 7 THE LONG ROAD HOME"))
        self.assertTrue(is_credit("CHAPTER 7 THE LONG ROAD HOME"))  # still a credit over the art
        # With its staff it is a credit block; a word that starts like it is no heading.
        self.assertFalse(chapter_heading("Chapter 5 Translation: Ann Lettering: Bo"))
        self.assertFalse(chapter_heading("CHAPTERS ARE FUN"))


class ColumnInkTest(unittest.TestCase):
    def test_letters_of_a_turned_line_beside_two_lines_do_not_join_them(self):
        # Manga teste 2 p8: "ARE YOU ALRIGHT?" turned beside "SOME- / -WHERE?" hid the blank row
        # between the two lines; one box over both was dropped by the OCR.
        from quality import without_columns
        mask = np.zeros((300, 300), np.uint8)
        mask[100:118, 140:220] = 255           # SOME-
        mask[122:140, 140:230] = 255           # -WHERE?
        for y in range(60, 200, 14):           # the turned line: letters one under the other
            mask[y:y + 11, 128:138] = 255
        column = (126, 58, 140, 202)
        ink = without_columns(mask > 0, [column])
        self.assertFalse(ink[60:200, 128:138].any())
        self.assertTrue(ink[100:118, 140:220].all() and ink[122:140, 140:230].all())
        # Without a tall column nothing changes.
        self.assertTrue(np.array_equal(without_columns(mask > 0, [(126, 58, 140, 90)]), mask > 0))


class ShortWordTest(unittest.TestCase):
    def page(self, top_word):
        gray = np.full((700, 700), 255, np.uint8)
        boxes = []
        for k, text in enumerate(("THE SMALL TALK", "OF THE OTHERS", "ON THE PAGE")):
            y = 560 + k * 40
            cv2.putText(gray, text, (300, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            boxes.append((298, y - h - 4, 302 + w, y + 6))
        for k, text in enumerate((top_word, "WAS", "LIKE", "SOME")):
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.6, 7)
            cv2.putText(gray, text, (150 - w // 2, 120 + k * 95), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 0, 7)
            if text == "SOME":  # the detector boxed only the last line of the shout
                boxes.append((150 - w // 2 - 4, 120 + k * 95 - h - 6, 150 + w // 2 + 4, 120 + k * 95 + 8))
        return gray, boxes

    def test_short_word_over_a_shout_is_a_line(self):
        # Manga teste 2 p10: "IT" over "WAS / LIKE / SOME..." in big letters had no box; narrower
        # than a line, it was never added and stayed in English over the translation.
        gray, boxes = self.page("II")   # two tall strokes: narrower than tall, as "IT" in a tall font
        repaired, _ = repair_lines(((gray < 128) * 255).astype(np.uint8), boxes, gray)
        added = [b for b, source in repaired if source is None]
        self.assertTrue(any(b[1] < 95 < b[3] for b in added), added)
        self.assertTrue(any(b[1] < 190 < b[3] for b in added), added)  # "WAS" as before
        # Wider than tall: a taller box was read as vertical text and lost.
        word = next(b for b in added if b[1] < 95 < b[3])
        self.assertGreater(word[2] - word[0], word[3] - word[1], word)

    def test_lone_mark_beside_a_shout_is_not_a_line(self):
        gray, boxes = self.page("")
        cv2.circle(gray, (330, 100), 30, 0, -1)  # a blot of the drawing beside the shout
        repaired, _ = repair_lines(((gray < 128) * 255).astype(np.uint8), boxes, gray)
        self.assertFalse(any(b[0] <= 330 <= b[2] and b[1] <= 100 <= b[3] for b, source in repaired if source is None))


class ArtLetteringTest(unittest.TestCase):
    """Lettering drawn for show over the drawing: a sticker, a line along a curve, stacked letters.
    All synthetic (the cases came from a manga's chapter opening)."""

    def sticker(self, letters=235, outline=20):
        image = np.full((200, 400, 3), 30, np.uint8)               # a dark drawing (a jacket)
        for x in range(-200, 400, 9):
            cv2.line(image, (x, 0), (x + 200, 199), (90, 90, 90), 1)
        cv2.rectangle(image, (50, 55), (350, 145), (250, 250, 250), -1)   # the light halo
        raw = np.zeros((200, 400), np.uint8)
        cv2.putText(raw, "NEW SERIES", (90, 112), cv2.FONT_HERSHEY_DUPLEX, 1.2, 255, 5)
        rim = (cv2.dilate(raw, np.ones((5, 5), np.uint8)) > 0) & (raw == 0)
        image[rim] = outline
        image[raw > 0] = letters
        return image, raw, [quad(85, 80, 315, 120)]

    def test_light_outlined_capitals_in_a_halo_are_a_sticker(self):
        image, raw, quads = self.sticker()
        found = quality.outlined_in_halo(image, raw, quads)
        self.assertIsNotNone(found)
        self.assertGreater(min(found[0]), 200)   # light letters
        self.assertLess(max(found[1]), 80)       # dark outline

    def test_dark_speech_on_paper_is_no_sticker(self):
        image = page(size=(400, 200))
        write(image, "HELLO THERE", (90, 112), (0, 0, 0))
        raw = text_mask(image, (255, 255, 255))
        self.assertIsNone(quality.outlined_in_halo(image, raw, [quad(85, 85, 300, 120)]))

    def test_light_letters_without_a_halo_are_no_sticker(self):
        image, raw, quads = self.sticker()
        image[(raw == 0) & (image.max(axis=2) > 200)] = 30         # the halo dark like the drawing
        self.assertIsNone(quality.outlined_in_halo(image, raw, quads))

    def arc(self, bend):
        gray = np.full((300, 400), 255, np.uint8)
        raw = np.zeros((300, 400), np.uint8)
        for k in range(7):
            t = k / 6.0
            x, y = int(60 + 260 * t), int(80 + bend * t * t)
            cv2.rectangle(raw, (x - 10, y - 12), (x + 10, y + 12), 255, -1)
            cv2.rectangle(raw, (x - 4, y - 6), (x + 4, y + 6), 0, -1)   # a hole: a letter, not a blot
        gray[raw > 0] = 0
        return gray, raw, quad(40, 50, 350, 80 + bend + 30)

    def test_letters_along_a_curve_are_read_turned_upright(self):
        gray, raw, q = self.arc(bend=100)
        found = quality.arc_letters(gray, raw, q)
        self.assertIsNotNone(found)
        self.assertEqual(len(found["centres"]), 7)
        self.assertLess(found["centres"][0][0], found["centres"][-1][0])   # left to right
        self.assertGreater(max(found["angles"]), quality.ARC_TILT)
        self.assertGreater(found["row"].shape[1], found["row"].shape[0])   # laid in a row

    def test_a_level_line_is_no_arc(self):
        gray, raw, q = self.arc(bend=0)
        self.assertIsNone(quality.arc_letters(gray, raw, q))

    def test_scattered_pieces_are_no_arc(self):
        gray, raw, q = self.arc(bend=100)
        raw[:, 150:330] = 0                                        # a wide gap between the letters
        gray[:, 150:330] = 255
        cv2.rectangle(raw, (330, 230), (350, 254), 255, -1)
        self.assertIsNone(quality.arc_letters(gray, raw, q))

    def column(self):
        gray = np.full((400, 200), 255, np.uint8)
        for k in range(5):
            y = 40 + 50 * k
            cv2.rectangle(gray, (90, y), (115, y + 34), 0, 3)      # stacked letters, 35 px tall
        return gray

    def test_a_stacked_column_grows_over_its_first_letters(self):
        gray = self.column()
        box = quality.stacked_reach(gray, (85, 140, 120, 280))     # the detector began at the third
        self.assertLessEqual(box[1], 40)
        self.assertGreaterEqual(box[3], 274)

    def test_a_stacked_column_does_not_grow_over_the_drawing(self):
        gray = self.column()
        gray[:130] = 255
        cv2.circle(gray, (102, 60), 45, 0, -1)                    # a blot of the drawing above it
        box = quality.stacked_reach(gray, (85, 140, 120, 280))
        self.assertGreater(box[1], 130)                           # its own first letter, not the blot


class StackedWordsTest(unittest.TestCase):
    def test_a_possessive_is_an_english_word(self):
        from engine_compat import stacked_words
        self.assertTrue(stacked_words("A MAN'S", "NAMS"))      # read stacked, the column is words
        self.assertFalse(stacked_words("XQZ", "HELLO"))          # stacked reading is no word: kept turned
        self.assertFalse(stacked_words("HELLO", "HELLO"))        # the same letters: nothing gained
        self.assertTrue(quality.reads_as_speech("THE MAN'S HAT."))


class ShoutColumnTest(unittest.TestCase):
    """A shout scrawled letter under letter, of which the detector boxed one letter (synthetic)."""

    def column(self, beside=False):
        gray = np.full((520, 300), 255, np.uint8)
        for k in range(6):
            y = 30 + 70 * k
            cv2.rectangle(gray, (120, y), (165, y + 50), 0, 6)       # letters 50 px tall, alone in their rows
            if beside:  # a paragraph: the rest of each line beside the letter
                cv2.rectangle(gray, (180, y), (225, y + 50), 0, 6)
                cv2.rectangle(gray, (60, y), (105, y + 50), 0, 6)
        return gray

    def test_one_boxed_letter_grows_into_its_column(self):
        gray = self.column()
        box = quality.stacked_reach(gray, (118, 165, 168, 240))      # the third letter, its top cut
        self.assertLessEqual(box[1], 30)
        count, letters = quality.stacked_letters(gray, box)
        self.assertEqual(count, 6)
        self.assertEqual(quality.letters_alone(gray, box), 1.0)

    def test_a_column_down_a_paragraph_is_not_alone(self):
        gray = self.column(beside=True)
        box = quality.stacked_reach(gray, (118, 165, 168, 240))
        self.assertLess(quality.letters_alone(gray, box), quality.STACK_ALONE)

    def test_stacked_reading_put_right(self):
        self.assertEqual(quality.stacked_text("M Y IPADI?"), "MY IPAD!?")
        self.assertEqual(quality.stacked_text("A MAN'S"), "A MAN'S")       # a word of one letter stays
        self.assertEqual(quality.stacked_text("HI?"), "HI?")               # a short word's "I" is a letter


class StutterLobeTest(unittest.TestCase):
    def test_a_stutter_off_the_axis_is_its_own_lobe(self):
        boxes = [(170, 481, 228, 509), (141, 498, 211, 534), (163, 530, 181, 548), (157, 552, 186, 570)]
        self.assertEqual(quality.stutter_split(boxes, ["WHA-", "WHAT", "IS", "IT?"]), [[0], [1, 2, 3]])

    def test_a_centred_stutter_stays_with_its_speech(self):
        boxes = [(150, 481, 200, 509), (141, 510, 211, 534), (163, 540, 181, 558), (157, 562, 186, 580)]
        self.assertIsNone(quality.stutter_split(boxes, ["WHA-", "WHAT", "IS", "IT?"]))

    def test_a_first_line_that_is_no_stutter_stays(self):
        boxes = [(170, 481, 228, 509), (141, 498, 211, 534), (163, 530, 181, 548), (157, 552, 186, 570)]
        self.assertIsNone(quality.stutter_split(boxes, ["OH", "WHAT", "IS", "IT?"]))


class HeavyLettersTest(unittest.TestCase):
    def lines(self, thickness):
        image = page(size=(400, 120))
        for k in range(7):  # capitals 32 px tall drawn as frames of the given stroke
            x = 20 + 38 * k
            cv2.rectangle(image, (x, 47), (x + 26, 79), (0, 0, 0), thickness)
        return image, [quad(15, 45, 300, 81)]

    def test_bold_capitals_are_heavy(self):
        image, quads = self.lines(9)
        self.assertTrue(quality.heavy_letters(image, quads))

    def test_usual_lettering_is_not(self):
        image, quads = self.lines(3)
        self.assertFalse(quality.heavy_letters(image, quads))


class FullwidthSignTest(unittest.TestCase):
    def test_a_fullwidth_tilde_is_no_japanese(self):
        from quality_text import has_cjk, plain_width
        self.assertEqual(plain_width("rostinho～ ♡"), "rostinho~ ♡")
        self.assertFalse(has_cjk(plain_width("rostinho～！")))
        self.assertTrue(has_cjk(plain_width("ありがとう～")))          # real Japanese stays Japanese
