"""No-emulator unit tests for melonDS (melondsds_libretro) backend adapter."""
import numpy as np
import pytest

from melonds_backend import (
    DS_BIT_TO_LIBRETRO_JOY,
    RAM_BASE,
    RAM_SIZE,
    bus_to_ram_offset,
    default_melonds_state_path,
    keymask_to_libretro_set,
    _MelonDSInput,
    _MelonDSMemory,
)
from ram_env import MarioRamEnv


def test_bus_to_ram_offset_valid():
    assert bus_to_ram_offset(0x02000000) == 0
    assert bus_to_ram_offset(0x0209DC00) == 0x09DC00
    assert bus_to_ram_offset(0x021C1890) == 0x1C1890
    assert bus_to_ram_offset(0x023FFFFF) == RAM_SIZE - 1
    assert bus_to_ram_offset(0x09DC00) == 0x09DC00


def test_bus_to_ram_offset_out_of_range():
    with pytest.raises(ValueError, match="outside DS main RAM"):
        bus_to_ram_offset(0x04000000)
    with pytest.raises(ValueError, match="outside DS main RAM"):
        bus_to_ram_offset(-1)


def test_keymask_to_libretro_set_maps_all_12_buttons():
    # A (bit 0 -> 8), RIGHT (bit 4 -> 7), X (bit 10 -> 9)
    assert keymask_to_libretro_set(0) == set()
    assert keymask_to_libretro_set(1 | 16 | 1024) == {8, 7, 9}
    # All 12 DS buttons map to 12 distinct Libretro joypad IDs
    assert len(set(DS_BIT_TO_LIBRETRO_JOY.values())) == 12


def test_default_melonds_state_path():
    assert default_melonds_state_path("data/state_1-1.ds1") == "data/state_1-1.melonds"


def test_melonds_input_add_remove_touch():
    inp = _MelonDSInput()
    inp.keypad_add_key(1 | 16)  # A + RIGHT
    assert inp._held == {8, 7}
    inp.keypad_rm_key(1)
    assert inp._held == {7}
    inp.touch_set_pos(130, 55)
    assert inp._touch_pressed is True and inp._touch_x == 130 and inp._touch_y == 55
    inp.touch_release()
    assert inp._touch_pressed is False


def test_melonds_memory_read_write():
    class FakeEmu:
        def __init__(self):
            self._ram = np.zeros(0x100, dtype=np.uint8)

    emu = FakeEmu()
    mem = _MelonDSMemory(emu)
    mem.write(RAM_BASE + 4, RAM_BASE + 4, 1, 5)
    mem.write(RAM_BASE + 8, RAM_BASE + 8, 4, 0xDEADBEEF)
    assert mem.read(RAM_BASE + 4, RAM_BASE + 4, 1, False) == 5
    assert mem.read(RAM_BASE + 8, RAM_BASE + 8, 4, False) == 0xDEADBEEF
    assert mem.read(RAM_BASE + 8, RAM_BASE + 8, 4, True) == -559038737
    assert len(mem.read(RAM_BASE, RAM_BASE + 16, 1, False)) == 16


def test_ram_env_offline_accepts_melonds_backend():
    env = MarioRamEnv(rom_path="missing.nds", state_path="missing.ds1",
                      backend="melonds", skip_render=True)
    assert env.has_emulator is False
    assert env.backend == "melonds"
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape
    obs2, _, _, _, _ = env.step(4)
    assert obs2.shape == env.observation_space.shape
