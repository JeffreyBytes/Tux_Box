# Credits

Parts of TuxBox are derived from other projects. Each keeps its own licence, and the notices below say what came from where.

## Shader compiler attribution

The RDNA decoder uses AMD’s MIT-licensed machine-readable instruction encodings. The default shader compiler build includes the TomBox-derived HLSL emitter and resource-binding code under Apache 2.0. See the compiler notice for the attribution and the files it covers. [Compiler notice](../tools/shader-compiler/NOTICE) · [AMD license](licenses/amd/isa-MIT.txt) · [TomBox license](licenses/tombox/Apache-2.0.txt)

## Storage codec attribution

`runtime/xcrdapi/codec` decodes the console's BCPack texture streams (BC1, BC3, BC4, BC5, BC6H and BC7) for DirectStorage requests.

- **The rANS lane decoder** follows Microsoft's MIT-licensed reference Verilog `mdu_minirans.v` at [2f6827d](https://github.com/microsoft/silicon-rans/tree/2f6827d8a4e6a78029c372f20d8b61f7cd408fc5). Its probability models are that file's `freq_table`, generated into `src/models.rs` by `gen_models.py`. [Microsoft licence](licenses/silicon-rans/MIT.txt)
- **The multi-lane feeder, the lockstep output and the block rebuilds** are ported from [bcpack-rs by Ahmet Dedeler](https://github.com/Ahmet-Dedeler/bcpack-rs), `MIT OR Apache-2.0`, used under Apache-2.0. The ported files keep its header.
  - From [5bf5cc5](https://github.com/Ahmet-Dedeler/bcpack-rs/tree/5bf5cc56ed56f1ababf1f9592300bd182ff90bd8) (22 Nov 2026): `src/rans.rs`, `src/bc1.rs` and `docs/BCPACK_SPEC.md`.
  - From [2d6333b](https://github.com/Ahmet-Dedeler/bcpack-rs/tree/2d6333b03af4eaa33b2cffe9a8ab0439424955dd) (27 Nov 2026): `src/format.rs`, `src/bcn.rs`, `src/bc7.rs`, and the BC1 index reference in `src/bc1.rs`.
  - From [c23cf5c](https://github.com/Ahmet-Dedeler/bcpack-rs/tree/c23cf5cef7e4aa94f505734a76ebb25c42dc5621) (29 Nov 2026): `decode_lanes_fast` and the layout of `DecodeTable` in `src/rans.rs` (added in [577bf3d](https://github.com/Ahmet-Dedeler/bcpack-rs/commit/577bf3d852451843b309636502e98108f3ac51dd); its burst carries draining lanes since c23cf5c).
- **The BC1, BC3, BC4, BC5 and BC7 format tables** can be regenerated from the checkout with Python alone. From the repository root, run `python runtime/xcrdapi/codec/gen_tables.py runtime/xcrdapi/codec/src/tables`. The generator uses checked-in responses to synthetic block and BC7 control queries. Those measurements were made with the PC BCPack tool in Microsoft GDK 261000’s Xbox Extensions. The runtime uses the generated Rust constants. [Measurements](../runtime/xcrdapi/codec/table_measurements.txt) · [Generator](../runtime/xcrdapi/codec/gen_tables.py) · [Original probe](../runtime/xcrdapi/codec/examples/table_probe.rs)
