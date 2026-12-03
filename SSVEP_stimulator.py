#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Continuous frequency-coded SSVEP stimulator.

Targets flicker continuously at distinct frequencies. A red cue rectangle
selects the attended target for 5 s in training and 3-5 s in testing; cue changes do not reset stimulus phase.
"""

import math
import sys

import glfw
from OpenGL.GL import (
    GL_COLOR_BUFFER_BIT,
    GL_MODELVIEW,
    GL_PROJECTION,
    GL_QUADS,
    GL_TRIANGLES,
    GL_TRUE,
    glBegin,
    glClear,
    glClearColor,
    glColor3f,
    glEnd,
    glFlush,
    glLoadIdentity,
    glMatrixMode,
    glOrtho,
    glVertex2f,
    glViewport,
)

from util import SharedState
from online_core import FrequencyPattern


class SSVEPStimulator:
    """GLFW + PyOpenGL continuous SSVEP stimulator."""

    _DEFAULT_SQUARE_SCALE_BY_M = {2: 0.22, 4: 0.22, 9: 0.22}
    _DEFAULT_GAP_SCALE_BY_M = {2: 0.45, 4: 0.45, 9: 0.45}
    _FONT_5X7 = {
        "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
        "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
        "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
        "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
        "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
        "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
        "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
        "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    }

    def __init__(
        self,
        shared_state: SharedState,
        required_refresh_rate: int = 600,
        square_scale_by_m=None,
        gap_scale_by_m=None,
    ):
        self.share = shared_state
        self.required_refresh_rate = int(required_refresh_rate)
        self.task_m = int(self.share.task_m.value)
        self.paradigm_mode = self.share.paradigm_mode
        self.passive_m2 = self.paradigm_mode == "passive"
        self.online = bool(self.share.online.value)
        self.stim_freq = float(self.share.frequency.value)
        self.square_scale_by_m = dict(self._DEFAULT_SQUARE_SCALE_BY_M)
        self.gap_scale_by_m = dict(self._DEFAULT_GAP_SCALE_BY_M)
        if square_scale_by_m is not None:
            self.square_scale_by_m.update(square_scale_by_m)
        if gap_scale_by_m is not None:
            self.gap_scale_by_m.update(gap_scale_by_m)
        self._space_pressed = False

        if not glfw.init():
            sys.exit("GLFW init failed")

        monitor = glfw.get_primary_monitor()
        mode = glfw.get_video_mode(monitor)
        self.refresh_rate = int(mode.refresh_rate)
        width, height = mode.size.width, mode.size.height

        glfw.window_hint(glfw.DOUBLEBUFFER, GL_TRUE)
        glfw.window_hint(glfw.SAMPLES, 0)
        glfw.window_hint(glfw.SRGB_CAPABLE, GL_TRUE)
        glfw.window_hint(glfw.REFRESH_RATE, self.refresh_rate)

        print(f"[Stim] Display: {width}x{height} @ {self.refresh_rate} Hz", flush=True)
        if self.refresh_rate != self.required_refresh_rate:
            print(
                f"[Stim] WARNING: expected {self.required_refresh_rate} Hz, "
                f"detected {self.refresh_rate} Hz. Continuing.",
                flush=True,
            )

        self.window = glfw.create_window(width, height, "SSVEP Frequency Coding", monitor, None)
        if not self.window:
            glfw.terminate()
            sys.exit("Window creation failed")

        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_HIDDEN)
        glfw.set_key_callback(self.window, self._key_callback)

        self.screen_width = width
        self.screen_height = height
        square_scale = self._scale_for_task(self.square_scale_by_m, "square")
        gap_scale = self._scale_for_task(self.gap_scale_by_m, "gap")
        self.square_side = min(width, height) * square_scale
        self.gap = self.square_side * gap_scale
        self.positions = self._make_positions()
        self._warn_if_layout_too_large()
        self.frequency_pattern = FrequencyPattern(self.share.frequency_config)
        glClearColor(0.0, 0.0, 0.0, 1.0)
        glViewport(0, 0, width, height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(-width / 2, width / 2, -height / 2, height / 2, -1.0, 1.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glClear(GL_COLOR_BUFFER_BIT)
        glfw.swap_buffers(self.window)
        glfw.poll_events()

    def _scale_for_task(self, values_by_m, name):
        value = float(values_by_m.get(self.task_m, values_by_m.get("default", 0.0)))
        if value <= 0.0:
            raise ValueError(f"{name} scale must be positive for task_m={self.task_m}")
        return value

    def _warn_if_layout_too_large(self):
        if not self.positions:
            return

        half = self.square_side / 2.0
        min_x = min(x - half for x, _ in self.positions)
        max_x = max(x + half for x, _ in self.positions)
        min_y = min(y - half for _, y in self.positions)
        max_y = max(y + half for _, y in self.positions)
        width_margin = self.screen_width * 0.5 - max(abs(min_x), abs(max_x))
        height_margin = self.screen_height * 0.5 - max(abs(min_y), abs(max_y))
        cue_margin = self.square_side * 0.35

        if width_margin < 0 or height_margin < cue_margin:
            print(
                "[Stim] WARNING: stimulus layout is close to or beyond the screen bounds. "
                f"width_margin={width_margin:.1f}px, height_margin={height_margin:.1f}px",
                flush=True,
            )

    def _make_positions(self):
        s = self.square_side
        step = s + self.gap
        if self.task_m == 2:
            return [(-step / 2.0, 0.0), (step / 2.0, 0.0)]
        if self.task_m == 4:
            return [
                (-step / 2.0, step / 2.0),
                (step / 2.0, step / 2.0),
                (-step / 2.0, -step / 2.0),
                (step / 2.0, -step / 2.0),
            ]
        return [
            (x * step, y * step)
            for y in (1, 0, -1)
            for x in (-1, 0, 1)
        ]

    def _key_callback(self, window, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_SPACE:
            self._space_pressed = True

    @staticmethod
    def _draw_quad(x1, y1, x2, y2):
        glBegin(GL_QUADS)
        glVertex2f(x1, y1)
        glVertex2f(x2, y1)
        glVertex2f(x2, y2)
        glVertex2f(x1, y2)
        glEnd()

    def _draw_text_5x7(self, text, x, y, pixel_size):
        cursor_x = float(x)
        pixel_size = float(pixel_size)
        gap = pixel_size
        for char in text.upper():
            if char == " ":
                cursor_x += pixel_size * 4.0
                continue

            glyph = self._FONT_5X7.get(char)
            if glyph is None:
                cursor_x += pixel_size * 6.0
                continue

            for row_idx, row in enumerate(glyph):
                for col_idx, val in enumerate(row):
                    if val != "1":
                        continue
                    x1 = cursor_x + col_idx * pixel_size
                    y1 = y - row_idx * pixel_size
                    self._draw_quad(x1, y1, x1 + pixel_size, y1 - pixel_size)
            cursor_x += pixel_size * 5.0 + gap

    def _draw_centered_text_5x7(self, text, center_y=0.0, pixel_size=12.0):
        text_width = 0.0
        for char in text.upper():
            text_width += pixel_size * (4.0 if char == " " else 6.0)
        text_width -= pixel_size
        text_height = pixel_size * 7.0
        x = -text_width / 2.0
        y = center_y + text_height / 2.0
        glColor3f(0.85, 0.85, 0.85)
        self._draw_text_5x7(text, x, y, pixel_size)

    def _draw_waiting_outlines(self):
        """Static location hints, drawn only alongside the start prompt."""
        h = self.square_side / 2.0
        width = min(2.0, h)
        glColor3f(0.5, 0.5, 0.5)
        for x, y in self.positions:
            self._draw_quad(x - h, y - h, x + h, y - h + width)
            self._draw_quad(x - h, y + h - width, x + h, y + h)
            self._draw_quad(x - h, y - h + width, x - h + width, y + h - width)
            self._draw_quad(x + h - width, y - h + width, x + h, y + h - width)

    def _draw_target_square(self, center, intensity):
        x, y = center
        h = self.square_side / 2.0
        glColor3f(float(intensity), float(intensity), float(intensity))
        self._draw_quad(x - h, y - h, x + h, y + h)

    def _draw_cue(self, label):
        x, y = self.positions[label - 1]
        h = self.square_side / 2.0
        cue_h = self.square_side * 0.08
        cue_gap = self.square_side * 0.12
        glColor3f(1.0, 0.0, 0.0)
        self._draw_quad(
            x - h,
            y - h - cue_gap - cue_h,
            x + h,
            y - h - cue_gap,
        )

    def _phase_intensities_for_frame(self, frame_idx):
        """Return deterministic frequency-coded, zero-phase square waves."""
        return self.frequency_pattern.intensities(int(frame_idx))
