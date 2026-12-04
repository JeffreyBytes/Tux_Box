//! Entry points: from an extracted shader to its translation.
use super::*;

mod abi;
mod compute_dxil;
mod exchange_loop;
mod pipeline;
mod prepared;
mod probes;
pub(in crate::hlsl) use abi::*;
pub use compute_dxil::{ComputeDxil, ShaderDxil, translate_compute_dxil};
pub use pipeline::*;
pub use probes::*;

/// Emit standalone DXIL for a supported compute or raster stage.
///
/// # Errors
/// Returns the unsupported stage, instruction or interface when lowering cannot preserve it.
pub fn translate_dxil(ex: &ShaderExtract, wave32_host: bool) -> Result<ShaderDxil, String> {
    if ex.stage == Stage::Compute {
        return translate_compute_dxil(ex, wave32_host);
    }
    if !matches!(ex.stage, Stage::Vertex | Stage::Pixel | Stage::Geometry | Stage::Mesh) {
        return Err(format!("direct: {:?} stage is not supported", ex.stage));
    }
    let insns = disassemble(&ex.isa);
    if !ex.isa.len().is_multiple_of(4)
        || insns.iter().any(|ins| !ins.is_complete())
        || !insns.iter().any(|ins| ins.mnemonic == "s_endpgm")
    {
        return Err("direct: incomplete raster instruction stream".into());
    }
    if ex.stage == Stage::Mesh {
        let bytes = direct::lower_mesh(ex, insns)?;
        return Ok(ShaderDxil { bytes, model: direct::MODEL });
    }
    let prepared =
        pipeline::prepare_stage(ex, insns, None, &mut false, true)?.ok_or("direct: unsupported raster preparation")?;
    let bytes = direct::lower_raster(&prepared.em)?;
    Ok(ShaderDxil { bytes, model: direct::MODEL })
}
