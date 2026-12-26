"""No-emulator unit tests for NooDS backend adapter and MarioRamEnv acceleration flags."""
import numpy as np
import pytest

from noods_backend import (
    RAM_BASE,
    RAM_SIZE,
    bus_to_ram_offset,
    default_noods_state_path,
    mask_to_key_indices,
    _NooDSInput,
    _NooDSMemory,
)
from ram_env import MarioRamEnv


def test_bus_to_ram_offset_valid():
    assert bus_to_ram_offset(0x02000000) == 0
    assert bus_to_ram_offset(0x0209DC00) == 0x09DC00
    assert bus_to_ram_offset(0x021C1890) == 0x1C1890
    assert bus_to_ram_offset(0x023FFFFF) == RAM_SIZE - 1
    # Already-offset addresses pass through
    assert bus_to_ram_offset(0x09DC00) == 0x09DC00


def test_bus_to_ram_offset_out_of_range():
    with pytest.raises(ValueError, match="outside DS main RAM"):
        bus_to_ram_offset(0x04000000)
    with pytest.raises(ValueError, match="outside DS main RAM"):
        bus_to_ram_offset(-1)


def test_mask_to_key_indices_matches_ds_keyinput():
    # KEY_A=1 (bit 0), KEY_RIGHT=16 (bit 4), KEY_X=1024 (bit 10)
    assert mask_to_key_indices(0) == []
    assert mask_to_key_indices(1) == [0]
    assert mask_to_key_indices(1 | 16 | 1024) == [0, 4, 10]


def test_default_noods_state_path():
    assert default_noods_state_path("data/state_1-1.ds1") == "data/state_1-1.noods"
    assert default_noods_state_path("data/game.ds2") == "data/game.noods"


def test_noods_input_diff_updates_only_changed_keys():
    events = []

    class FakeNds:
        def press_key(self, idx):
            events.append(("press", idx))

        def release_key(self, idx):
            events.append(("release", idx))

    class FakeEmu:
        _nds = FakeNds()

    inp = _NooDSInput(FakeEmu())
    inp.keypad_add_key(1 | 16)  # A + RIGHT
    assert events == [("press", 0), ("press", 4)]
    events.clear()
    inp.keypad_add_key(16 | 1024)  # RIGHT already held, add X
    assert events == [("press", 10)]
    events.clear()
    inp.keypad_rm_key(1)  # release A
    assert events == [("release", 0)]
    assert inp.keypad_get() == (16 | 1024)


def test_noods_memory_single_and_range_reads():
    class FakeNds:
        def __init__(self):
            self.buf = bytearray(0x20)
            self.buf[0:4] = (0x12345678).to_bytes(4, "little")
            self.buf[4] = 5

        def read_ram_u8(self, off):
            return self.buf[off]

        def read_ram_u32(self, off):
            return int.from_bytes(self.buf[off:off + 4], "little")

        def read_map(self, s, e):
            return list(self.buf[s:e])

    class FakeEmu:
        _nds = FakeNds()

    mem = _NooDSMemory(FakeEmu())
    assert mem.read(RAM_BASE + 4, RAM_BASE + 4, 1, False) == 5
    assert mem.read(RAM_BASE, RAM_BASE, 4, False) == 0x12345678
    assert mem.read(RAM_BASE, RAM_BASE + 5, 1, False) == bytes(FakeNds().buf[:5])


def test_ram_env_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unknown backend"):
        MarioRamEnv(rom_path="missing.nds", state_path="missing.ds1", backend="invalid")


def test_ram_env_offline_accepts_skip_render_and_noods_backend():
    env1 = MarioRamEnv(rom_path="missing.nds", state_path="missing.ds1",
                       backend="desmume", skip_render=True)
    assert env1.has_emulator is False
    assert env1.skip_render is True
    obs, _ = env1.reset()
    assert obs.shape == env1.observation_space.shape

    env2 = MarioRamEnv(rom_path="missing.nds", state_path="missing.ds1",
                       backend="noods", skip_render=True)
    assert env2.has_emulator is False
    assert env2.backend == "noods"
    env2.reset()
    obs2, _, _, _, _ = env2.step(4)
    assert obs2.shape == env2.observation_space.shape
