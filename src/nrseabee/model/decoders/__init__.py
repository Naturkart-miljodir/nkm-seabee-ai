"""Custom segmentation decoders, registered with terratorch's decoder registry.

Importing this package registers every decoder below with
``TERRATORCH_DECODER_REGISTRY`` (each module decorates its class with
``@TERRATORCH_DECODER_REGISTRY.register``), so models built through
``EncoderDecoderFactory`` can select them by class name, e.g.
``decoder="MLPDecoder"``.

To add a decoder:
  1. Create ``decoders/<name>.py`` with a class decorated by
     ``@TERRATORCH_DECODER_REGISTRY.register``.
  2. Import it here, otherwise it never registers and the factory raises a
     registry-lookup error at build time.
"""

from nrseabee.model.decoders.mlp_decoder import MLPDecoder  # noqa: F401

__all__ = ["MLPDecoder"]
