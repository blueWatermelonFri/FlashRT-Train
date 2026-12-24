"""Check the framework-free input boundary before passing addresses to C."""

import numpy as np
import pytest

from flashrt_train import device, native


class Storage:
    """Only allocate tokens for addresses. No native library or device needed."""

    _h = 1

    def device_alloc(self, size):
        return 4096

    def device_free(self, address):
        assert address == 4096


def test_array_lifetime():
    host = device.Array(None, (2, 4))
    with pytest.raises(ValueError, match="host arrays"):
        native._device_ptr(host)
    owner = Storage()
    data = device.Array(owner, (2, 4))
    view = data[1].reshape(2, 2)
    assert native._device_ptr(view) == 4096 + 4 * 4
    data.free()
    with pytest.raises(ValueError, match="freed"):
        view.data_ptr()
    new = device.Array(owner, (1,))
    owner._h = None
    with pytest.raises(ValueError, match="closed"):
        new.data_ptr()


def test_step_array_layout():
    storage = Storage()
    trainer = native.Trainer.__new__(native.Trainer)
    trainer.cameras = trainer.image_frames = 1
    trainer.text_tokens, trainer.suffix_len, trainer._action_width = 7, 3, 2
    inputs = dict(
        images=[device.Array(storage, (1, 3, 224, 224), device.BF16)],
        lang_tokens=device.Array(storage, (1, 7), np.int64),
        lang_masks=np.ones((1, 7), np.uint8),
        actions=device.Array(storage, (1, 3, 2), np.float32),
        actions_dtype="f32",
        noise=device.Array(storage, (1, 3, 2), np.float32),
        loss_mask=device.Array(storage, (1, 3, 2), device.BF16),
        time=np.ones(1, np.float32),
    )
    packed, _ = trainer._inputs(**inputs)
    assert packed.loss_mask_dtype == native.BF16
    for key, invalid in (
        ("images", [device.Array(storage, (1, 3, 224, 224))]),
        ("lang_tokens", device.Array(storage, (1, 7), np.int32)),
        ("actions", device.Array(storage, (1, 3, 1))),
        ("noise", device.Array(storage, (1, 3, 2), device.BF16)),
        ("loss_mask", device.Array(storage, (1, 1, 2))),
    ):
        with pytest.raises(ValueError, match=key):
            trainer._inputs(**{**inputs, key: invalid})

    # A policy receives its own x, including BF16, with no noise operand.
    x = device.Array(storage, (1, 3, 2), device.BF16)
    policy = {**inputs, "actions": x, "actions_dtype": "bf16", "noise": None}
    packed, _ = trainer._inputs(**policy, policy=True)
    assert packed.actions_dtype == native.BF16 and packed.noise is None
    with pytest.raises(TypeError, match="device tensor"):
        trainer._inputs(**policy)


def test_pixel_conversion_rejects_host_and_short_views():
    trainer = native.Trainer.__new__(native.Trainer)
    storage = Storage()
    pixels = device.Array(storage, (2, 224, 224, 3), np.uint8)
    images = device.Array(storage, (2, 3, 224, 224), device.BF16)
    for src, dst in (
        (pixels, images[:1]),
        (pixels[:1], images),
        (device.Array(None, pixels.shape, pixels.dtype), images),
        (pixels, np.zeros(images.shape, images.dtype)),
        (images, pixels),
    ):
        with pytest.raises(ValueError):
            trainer.images_to_model(src, dst, 2, 224, 224)
