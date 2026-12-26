"""NooDS (PyNDS / cnds) fast emulator backend for MarioRamEnv and DualObsEnv.

Provides a drop-in duck-type adapter (`NooDSEmulator`) matching the subset of
the `py-desmume` `DeSmuME` API used by `MarioRamEnv`, `DualObsEnv`, and
`RamState`:
  - `emu.open(rom_path)`
  - `emu.savestate.load_file(path)` / `save_file(path)`
  - `emu.input.keypad_add_key(mask)` / `keypad_rm_key(mask)` / `keypad_update(mask)`
  - `emu.memory.read(start, end, size, signed)` / `write(...)`
  - `emu.cycle()` / `emu.skip_next_frame()` / `emu.step_frames(n, skip_render=False)`
  - `emu.display_buffer_as_rgbx()` (BGRA top+bottom layout matching DeSmuME)
  - `emu.destroy()`

Key architectural differences vs `py-desmume 0.0.9`:
  1. `cnds` (NooDS) runs 2x-5x faster per process than DeSmuME's Interpreter
     core and supports multiple independent emulator instances per process.
  2. `cnds` main-RAM reads take offsets from `0x02000000` (`addr - 0x02000000`).
     This adapter translates DS bus addresses automatically.
  3. `cnds.Nds.get_top_nds_frame()` returns RGBA; `display_buffer_as_rgbx()`
     swizzles to BGRA so `DualObsEnv._pixels()` (`COLOR_BGR2GRAY`) sees the
     same channel order as DeSmuME.
  4. Savestate formats differ between DeSmuME (`.ds1`) and NooDS (`.noods`).
     `ensure_noods_state()` builds a NooDS savestate directly from the ROM
     using the same scripted cold-boot sequence as `src/cold_boot.py`.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import tempfile
from typing import Optional

import numpy as np

try:
    import cnds
except ImportError:
    cnds = None

RAM_BASE = 0x02000000
RAM_SIZE = 0x00400000  # 4 MiB Nintendo DS main RAM

# DS KEYINPUT bit index (0..11) matches desmume.controls.keymask(Keys.*)
_KEY_NAME_TO_IDX = {
    "A": 0, "B": 1, "SELECT": 2, "START": 3,
    "RIGHT": 4, "LEFT": 5, "UP": 6, "DOWN": 7,
    "R": 8, "L": 9, "X": 10, "Y": 11,
}


def bus_to_ram_offset(addr: int) -> int:
    """Translate a DS ARM9 main-RAM bus address (0x02000000..0x023FFFFF)
    to a 0-based offset for `cnds.Nds.read_ram_*`. Addresses already in
    `0..RAM_SIZE-1` pass through unchanged."""
    if RAM_BASE <= addr < RAM_BASE + RAM_SIZE:
        return addr - RAM_BASE
    if 0 <= addr < RAM_SIZE:
        return addr
    raise ValueError(f"Address 0x{addr:08X} is outside DS main RAM (0x02000000..0x023FFFFF)")


def mask_to_key_indices(mask: int) -> list[int]:
    """Return the NooDS key indices (0..11) set in a DeSmuME keymask."""
    return [i for i in range(12) if (mask & (1 << i))]


class _NooDSInput:
    def __init__(self, emu: "NooDSEmulator"):
        self._emu = emu
        self._mask = 0

    def keypad_get(self) -> int:
        return self._mask

    def keypad_update(self, keys: int) -> int:
        old = self._mask
        new = int(keys) & 0x0FFF
        changed = old ^ new
        nds = self._emu._nds
        if nds is not None and changed:
            for i in range(12):
                bit = 1 << i
                if changed & bit:
                    if new & bit:
                        nds.press_key(i)
                    else:
                        nds.release_key(i)
        self._mask = new
        return self._mask

    def keypad_add_key(self, key: int):
        self.keypad_update(self._mask | int(key))

    def keypad_rm_key(self, key: int):
        self.keypad_update(self._mask & ~int(key))

    def touch_set_pos(self, x: int, y: int):
        if self._emu._nds is not None:
            self._emu._nds.set_touch_input(int(x), int(y))
            self._emu._nds.touch_input()

    def touch_release(self):
        if self._emu._nds is not None:
            self._emu._nds.release_touch_input()
            self._emu._nds.clear_touch_input()


class _NooDSMemory:
    def __init__(self, emu: "NooDSEmulator"):
        self._emu = emu

    def read(self, start: int, end: int, size: int = 1, signed: bool = False):
        nds = self._emu._nds
        if nds is None:
            raise RuntimeError("NooDS ROM not opened")
        off_start = bus_to_ram_offset(start)
        if start == end:
            if size == 1:
                return nds.read_ram_i8(off_start) if signed else nds.read_ram_u8(off_start)
            if size == 2:
                return nds.read_ram_i16(off_start) if signed else nds.read_ram_u16(off_start)
            if size == 4:
                return nds.read_ram_i32(off_start) if signed else nds.read_ram_u32(off_start)
            raise ValueError(f"Unsupported read size: {size}")
        off_end = bus_to_ram_offset(end)
        raw = bytes(nds.read_map(off_start, off_end))
        if size == 1 and not signed:
            return raw
        dtype = {
            (1, True): "<i1", (1, False): "<u1",
            (2, True): "<i2", (2, False): "<u2",
            (4, True): "<i4", (4, False): "<u4",
        }[(size, bool(signed))]
        return np.frombuffer(raw, dtype=dtype).tolist()

    def write(self, start: int, end: int, size: int, values):
        nds = self._emu._nds
        if nds is None:
            raise RuntimeError("NooDS ROM not opened")
        off_start = bus_to_ram_offset(start)
        if start == end:
            val = values[0] if isinstance(values, (list, tuple)) else int(values)
            if size == 1:
                nds.write_ram_u8(off_start, int(val) & 0xFF)
            elif size == 2:
                nds.write_ram_u16(off_start, int(val) & 0xFFFF)
            elif size == 4:
                nds.write_ram_u32(off_start, int(val) & 0xFFFFFFFF)
            else:
                raise ValueError(f"Unsupported write size: {size}")
        else:
            nds.write_map(off_start, list(values))


class _NooDSSavestate:
    def __init__(self, emu: "NooDSEmulator"):
        self._emu = emu

    def load_file(self, file_name: str):
        if self._emu._nds is None:
            raise RuntimeError("NooDS ROM not opened")
        if not os.path.exists(file_name):
            raise FileNotFoundError(f"NooDS savestate not found: {file_name}")
        self._emu._nds.load_state(file_name)
        self._emu.input._mask = 0

    def save_file(self, file_name: str):
        if self._emu._nds is None:
            raise RuntimeError("NooDS ROM not opened")
        os.makedirs(os.path.dirname(os.path.abspath(file_name)), exist_ok=True)
        self._emu._nds.save_state(file_name)


class NooDSEmulator:
    """DeSmuME-compatible wrapper around `cnds.Nds` (NooDS core)."""

    def __init__(self, threaded_2d: bool = False, threaded_3d: bool = False):
        if cnds is None:
            raise ImportError("pynds (cnds) is not installed; install with `pip install --no-deps pynds==0.0.4`")
        # Configure fast headless defaults before creating Nds instance.
        # Note: arm7_hle MUST stay 0 (NSMB DS fails to boot with arm7_hle=1).
        cnds.config.set_emulate_audio(0)
        cnds.config.set_fps_limiter(0)
        cnds.config.set_screen_filter(0)
        cnds.config.set_rom_in_ram(1)
        cnds.config.set_arm7_hle(0)
        cnds.config.set_threaded_2d(1 if threaded_2d else 0)
        cnds.config.set_threaded_3d(1 if threaded_3d else 0)
        cnds.config.set_frame_skip(0)

        self._nds = None
        self._input = _NooDSInput(self)
        self._memory = _NooDSMemory(self)
        self._savestate = _NooDSSavestate(self)
        self._rgba_buf = np.empty((384, 256, 4), dtype=np.uint8)
        self._skip_next = False

    @property
    def input(self):
        return self._input

    @property
    def memory(self):
        return self._memory

    @property
    def savestate(self):
        return self._savestate

    def open(self, rom_path: str):
        if not os.path.exists(rom_path):
            raise FileNotFoundError(f"ROM not found: {rom_path}")
        self._nds = cnds.Nds(rom_path, "", False)

    def volume_set(self, volume: int):
        cnds.config.set_emulate_audio(1 if volume > 0 else 0)

    def skip_next_frame(self):
        self._skip_next = True

    def cycle(self, with_joystick: bool = False):
        cnds.config.set_frame_skip(0)
        self._nds.run_until_frame()
        self._nds.get_frame()
        self._skip_next = False

    def step_frames(self, n_frames: int, skip_render: bool = False, on_cycle=None):
        """Advance `n_frames` emulated frames. When `skip_render=True` and no
        `on_cycle` callback is attached, uses NooDS's native `frame_skip`
        (chunked to <= 7 per call) to skip intermediate 2D/3D renders."""
        n_frames = int(n_frames)
        if n_frames <= 0:
            return
        if skip_render and on_cycle is None and n_frames > 1:
            rem = n_frames
            while rem > 0:
                chunk = min(rem, 4)
                cnds.config.set_frame_skip(chunk - 1)
                self._nds.run_until_frame()
                self._nds.get_frame()
                rem -= chunk
            cnds.config.set_frame_skip(0)
        else:
            cnds.config.set_frame_skip(0)
            for _ in range(n_frames):
                self._nds.run_until_frame()
                self._nds.get_frame()
                if on_cycle is not None:
                    on_cycle()

    def display_buffer_as_rgbx(self) -> memoryview:
        """Return (384, 256, 4) BGRA buffer matching DeSmuME's channel layout."""
        top = self._nds.get_top_nds_frame()
        # Swizzle RGBA -> BGRA so DualObsEnv._pixels (COLOR_BGR2GRAY) matches DeSmuME.
        # Only the top screen is read by DualObsEnv/MarioNdsEnv; skipping get_bot_nds_frame
        # avoids unnecessary C++ framebuffer copies.
        self._rgba_buf[:192, :, 0] = top[:, :, 2]
        self._rgba_buf[:192, :, 1] = top[:, :, 1]
        self._rgba_buf[:192, :, 2] = top[:, :, 0]
        self._rgba_buf[:192, :, 3] = top[:, :, 3]
        del top
        return memoryview(self._rgba_buf)

    def destroy(self):
        # pynds 0.0.4's C++ ~Nds() destructor access-violates (0xC0000005) on
        # Windows after load_state(). Pin the handle so ~Nds() is not invoked
        # during env.close() or interpreter shutdown; the OS reclaims memory
        # cleanly when the worker process exits.
        if self._nds is not None:
            ctypes.pythonapi.Py_IncRef(ctypes.py_object(self._nds))
            self._nds = None


def default_noods_state_path(desmume_state_path: str) -> str:
    """Derive a sibling `.noods` savestate path from a DeSmuME `.ds1` path."""
    stem, _ = os.path.splitext(desmume_state_path)
    return stem + ".noods"


def build_noods_state(out_path: str, rom_path: str, course: str = "1-1") -> str:
    """Build a NooDS savestate directly from the bare ROM using `cold_boot.COURSES`."""
    import cold_boot
    if course not in cold_boot.COURSES:
        raise ValueError(f"Unknown course {course!r}; available: {sorted(cold_boot.COURSES)}")
    script = cold_boot.COURSES[course]["script"]

    tmp_dir = tempfile.mkdtemp(prefix="noods_state_")
    try:
        tmp_rom = os.path.join(tmp_dir, "nsmb.nds")
        shutil.copy2(rom_path, tmp_rom)
        emu = NooDSEmulator(threaded_2d=False, threaded_3d=False)
        emu.open(tmp_rom)

        for step in script:
            op = step[0]
            if op == "wait":
                emu.step_frames(step[1], skip_render=False)
            elif op == "key":
                idx = _KEY_NAME_TO_IDX[step[1]]
                emu.input.keypad_add_key(1 << idx)
                emu.step_frames(5, skip_render=False)
                emu.input.keypad_rm_key(1 << idx)
                emu.step_frames(12, skip_render=False)
            elif op == "touch":
                emu.input.touch_set_pos(step[1], step[2])
                emu.step_frames(6, skip_render=False)
                emu.input.touch_release()
                emu.step_frames(20, skip_render=False)
            elif op == "poke":
                _, addr, size, val = step
                emu.memory.write(addr, addr, size, val)
            elif op == "hold":
                _, n, writes = step
                for _ in range(n):
                    emu.cycle()
                    for addr, size, val in writes:
                        emu.memory.write(addr, addr, size, val)
            elif op == "save":
                emu.savestate.save_file(out_path)
        emu.destroy()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_path


def ensure_noods_state(state_path: str, rom_path: str, course: str = "1-1") -> str:
    """Return `state_path`, building it from the ROM if missing."""
    if not os.path.exists(state_path):
        build_noods_state(state_path, rom_path, course=course)
    return state_path
