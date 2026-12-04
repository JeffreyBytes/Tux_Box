//! NGG allocation and exports become one mesh output allocation per workgroup.
//! A logical 64-lane guest wave takes its lane numbers from the group index.
use super::*;
use crate::ShaderExtract;
use crate::hlsl::{mesh_exports, mesh_launch};
use tuxbox_dxil::raster::Mesh;

pub(in crate::hlsl) fn lower_mesh(ex: &ShaderExtract, insns: Vec<Insn>) -> Result<Vec<u8>, String> {
    let info = ex.mesh_info.ok_or("direct: missing mesh launch information")?;
    if info.vertices != 128
        || info.primitives != 128
        || info.threads != [128, 1, 1]
        || info.topology != 2
        || info.payload != 0
        || info.shared_bytes != 0
        || !ex.input_sig.is_empty()
        || !ex.primitive_sig.is_empty()
        || ex.output_sig.iter().filter(|e| e.sysval == 1).count() != 1
        || ex.output_sig.iter().any(|e| !matches!(e.sysval, 0..=2) || !matches!(e.comp_type, 1..=3 | 6))
    {
        return Err("direct: unsupported mesh launch or output interface".into());
    }
    let exports = mesh_exports::recognize(&insns, info.vertices, crate::hlsl::mesh::clip_mask(ex)?)?;
    if !exports.primitive_exports.is_empty() {
        return Err("direct: unexpected mesh primitive attribute".into());
    }
    mesh_launch::validate(&insns[..exports.start], 7, exports.lane_index)?;
    let mut outputs = elements(&ex.output_sig, Stage::Mesh, false, &ex.flat_outputs)?;
    let (max_vertices, use_cull) = crate::hlsl::mesh::output_limits(ex, info.vertices)?;
    for e in &mut outputs {
        e.used = (1 << e.columns) - 1;
    }
    let cull = Element {
        name: "SV_CullPrimitive".into(),
        index: 0,
        system: 25,
        semantic: 30,
        component: 1,
        register: u8::MAX,
        first: 0,
        columns: 1,
        interpolation: 1,
        used: 1,
    };
    let raster = Raster {
        stage: StageKind::Mesh,
        geometry: None,
        mesh: Some(Mesh {
            vertices: u16::try_from(max_vertices).expect("mesh launch limit"),
            primitives: info.primitives,
            threads: info.threads,
            shared_bytes: 8,
            outputs: if use_cull { vec![cull] } else { vec![] },
        }),
        early_depth: false,
        inputs: vec![],
        outputs,
        dependencies: vec![],
    };
    let export_pc = insns[exports.start].pc();
    let mut em = Emitter::new(ex, insns);
    em.insns.truncate(exports.start);
    let heap = crate::hlsl::mesh_heap_base(ex);
    if !ex.resources.is_empty() || heap.is_some() {
        let layout =
            crate::hlsl::mesh_bindings::read(ex).ok_or("direct: mesh resources need a verified pipeline root")?;
        if ex.root_sig.as_ref().is_none_or(|r| r.flags & 0x200 != 0) || !layout.replacements.is_empty() {
            return Err("direct: mesh resources need their matching host root layout".into());
        }
        if let Some(base) = heap {
            if !(8..=104).contains(&base) || layout.takes_sgpr(base) {
                return Err("direct: invalid mesh resource heap argument".into());
            }
            let root = ex.root_sig.as_ref().expect("verified mesh root");
            if root.params.iter().any(|p| {
                matches!(p.kind, crate::meta::RootParamKind::Descriptor { kind: 3, register: 0 | 1, space: 32766 })
                    && !matches!(p.visibility, 0 | 7)
            }) {
                return Err("direct: mesh heap table is hidden from the mesh stage".into());
            }
            em.resource_heap_base = Some(base);
            em.compute_heap = true;
        }
        em.mesh_bindings = Some(layout);
        em.resolve_resources().map_err(|reason| format!("direct: unresolved mesh resource ({reason})"))?;
        em.resolve_structured_strides();
        em.prepare_field_reads();
    }
    let sites = BTreeSet::new();
    let mut l = Lowering::new(&em, false, false, false, &sites)?;
    let (void, word) = (l.dx.t.void, l.dx.t.i32);
    let ty = l.dx.m.ty(Type::Function(void, vec![]));
    let main = l.dx.m.function("main", ty, &[]);
    let one = l.dx.i32(1);
    let zero = l.dx.i32(0);
    l.body.set_initial(Reg::ExecLo, one);
    l.body.set_initial(Reg::Hw(0), l.dx.i32(0xc0));
    l.body.seal(0);
    let tid = l.dx.op("dx.op.flattenedThreadIdInGroup.i32", word, &[], &[Attr::NoUnwind, Attr::ReadNone]);
    let call = l.dx.call(tid, 96, &[]);
    let lane = l.body.push(0, call, Some(word));
    let group = l.dx.op("dx.op.groupId.i32", word, &[word], &[Attr::NoUnwind, Attr::ReadNone]);
    let call = l.dx.call(group, 94, &[zero]);
    let group = l.body.push(0, call, Some(word));
    let six = l.dx.i32(6);
    let shift = l.dx.i32(24);
    let seven = l.dx.i32(7);
    let wave = l.bin(0, BinOp::LShr, lane, six);
    let packed_wave = l.bin(0, BinOp::Shl, wave, shift);
    let packed_group = l.bin(0, BinOp::Shl, group, seven);
    l.body.write(Reg::S(3), 0, packed_wave);
    l.body.write(Reg::V(5), 0, packed_group);
    let mut defined = BTreeMap::from([(Reg::S(3), Defined::Word), (Reg::V(5), Defined::WaveUniform)]);
    if let Some(base) = em.resource_heap_base {
        defined.insert(Reg::S(base), Defined::HeapTable);
        defined.insert(Reg::S(base + 1), Defined::MeshHeapUpper);
    }
    if let Some(mesh) = &em.mesh_bindings {
        for &(table, _) in mesh.tables.keys() {
            defined.insert(Reg::S(table), Defined::Table(table));
        }
        for &root in mesh.raw.keys() {
            defined.insert(Reg::S(root), Defined::RawAddress(root, 0));
            defined.insert(Reg::S(root + 1), Defined::RawAddress(root, 1));
        }
        for (&base, &(register, space, count)) in &mesh.constants {
            let handle = l.handle(dx::Resource { kind: dx::Kind::Constants(count * 4), register, space });
            let row = l.constant_row(0, handle, zero);
            for k in 0..count {
                let reg = Reg::S(base + u8::try_from(k).expect("at most four root words"));
                let value = l.row_word(0, row, k);
                l.body.write(reg, 0, value);
                defined.insert(reg, Defined::Word);
            }
        }
    }
    let mut state =
        branch::State { defined, quad: None, bary_overwritten: false, discard: None, packs: HashMap::new() };
    let mut forward = branch::Forward::default();
    let mut block = 0;
    let mut instructions = em.insns.iter().enumerate();
    while let Some((i, ins)) = instructions.next() {
        l.current = i;
        if forward.next() == Some(i) {
            block = forward.enter(&mut l, block, &mut state)?;
        }
        if ins.mnemonic == "s_branch" || branch::conditional(ins) {
            let target = if ins.pc() + 4 + 4 * ins.aux.imm == export_pc {
                em.insns.len()
            } else {
                branch::target(&em.insns, ins)?
            };
            if target <= i {
                return Err("direct: backward mesh branch".into());
            }
            if ins.mnemonic == "s_branch" {
                forward.add(branch::Scope::jump(&mut l, block, &state, target));
                forward.ended();
                let next = forward.next().expect("added mesh edge");
                if next > i + 1 {
                    instructions.nth(next - i - 2);
                }
            } else {
                let (scope, inside) = branch::Scope::begin(&mut l, block, &state, target)?;
                forward.add(scope);
                block = inside;
            }
            continue;
        }
        let defined = &mut state.defined;
        if branch::invalidates_condition(ins) {
            defined.remove(&Reg::Scc);
        }
        if ins.enc == Enc::Sopc && ins.mnemonic.starts_with("s_cmp_") && ins.mnemonic.ends_with("32") {
            for src in &ins.src {
                l.check_raster_operand(src, defined)?;
            }
            l.sopc(ins, block)?;
            defined.insert(Reg::Scc, Defined::Word);
            continue;
        }
        if resources::lower(&mut l, block, ins, defined, None)? {
            continue;
        }
        if l.raster_scratch(block, ins, defined)? {
            continue;
        }
        if l.mesh_wave_mask(block, ins, defined)? {
            continue;
        }
        let reg = match (ins.mnemonic.as_str(), ins.dst.as_slice(), ins.src.as_slice()) {
            ("s_nop" | "v_nop" | "s_waitcnt" | "s_inst_prefetch", _, _) => continue,
            ("s_mov_b64", [Opnd::ExecLo], [Opnd::ConstInt(-1)]) => continue,
            // Every admitted body path still executes a full 64-lane guest
            // wave. Saving EXEC exposes both guest words to scalar arithmetic.
            ("s_mov_b64", [Opnd::Sgpr(dst @ 0..=104)], [Opnd::ExecLo]) if dst.is_multiple_of(2) => {
                let full = l.dx.i32(u32::MAX);
                for r in [*dst, dst + 1] {
                    l.body.write(Reg::S(r), block, full);
                    defined.insert(Reg::S(r), Defined::Word);
                }
                continue;
            }
            ("s_mov_b64", [Opnd::ExecLo], [Opnd::Sgpr(src @ 0..=104)]) if src.is_multiple_of(2) => {
                let full = l.dx.i32(u32::MAX);
                if ![*src, src + 1]
                    .into_iter()
                    .all(|r| defined.get(&Reg::S(r)) == Some(&Defined::Word) && l.body.read(Reg::S(r), block) == full)
                {
                    return Err("direct: mesh EXEC restore needs a full guest wave".into());
                }
                continue;
            }
            ("v_readfirstlane_b32", [Opnd::Sgpr(dst)], [Opnd::Vgpr(src)])
                if defined.get(&Reg::V(*src)) == Some(&Defined::WaveUniform) =>
            {
                let value = l.body.read(Reg::V(*src), block);
                l.body.write(Reg::S(*dst), block, value);
                Reg::S(*dst)
            }
            ("v_readfirstlane_b32", _, _) => {
                return Err(format!(
                    "direct: mesh v_readfirstlane_b32 needs a wave-uniform source at {:#x}",
                    ins.offset
                ));
            }
            (
                op @ ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32"),
                [dst @ Opnd::Vgpr(_)],
                [Opnd::ConstInt(-1), base, ..],
            ) if ins.aux.sdwa.is_none() && ins.aux.imm == 0 && ins.aux.imm2 == 0 && ins.aux.mask == 0 => {
                l.check_raster_operand(base, defined)?;
                let mask = l.dx.i32(63);
                let half = l.dx.i32(32);
                let index = l.bin(block, BinOp::And, lane, mask);
                let below = l.compare(block, Predicate::Ult, index, half);
                let low = l.select(block, below, index, half);
                let count = if op == "v_mbcnt_hi_u32_b32" { l.bin(block, BinOp::Sub, index, low) } else { low };
                let base = l.read(block, base)?;
                let result = l.bin(block, BinOp::Add, base, count);
                let reg = l.reg(dst)?;
                l.body.write(reg, block, result);
                reg
            }
            // Two scalar words of the guest's unsigned division and clamp
            // idioms. The SCC they set stays undefined for later branches.
            ("s_not_b32" | "s_min_u32", [dst @ Opnd::Sgpr(_)], sources) => {
                for src in sources {
                    l.check_raster_operand(src, defined)?;
                }
                l.instruction(i, block)?;
                l.reg(dst)?
            }
            ("s_cselect_b32", _, _) if !defined.contains_key(&Reg::Scc) => {
                return Err("direct: unsupported mesh scalar select".into());
            }
            _ => l.raster_alu(block, ins, defined)?,
        };
        let uniform = l.mesh_uniform_write(block, ins, defined);
        defined.insert(reg, if uniform { Defined::WaveUniform } else { Defined::Word });
    }
    // Converge all paths before the workgroup-wide output allocation and barrier.
    if forward.next() == Some(em.insns.len()) {
        l.current = em.insns.len();
        block = forward.enter(&mut l, block, &mut state)?;
        l.current -= 1;
    }
    let defined = state.defined;
    for op in [&exports.vertices, &exports.primitives, &exports.connectivity] {
        l.check_raster_operand(op, &defined)?;
    }
    let vertices = l.read(block, &exports.vertices)?;
    let primitives = l.read(block, &exports.primitives)?;
    let connection = l.read(block, &exports.connectivity)?;
    let params = crate::hlsl::params::outputs(ex, &ex.output_sig);
    let mut attributes = Vec::new();
    for e in &raster.outputs {
        let param = (e.semantic == 0)
            .then(|| {
                params
                    .iter()
                    .enumerate()
                    .find(|(_, p)| p.channel(u32::from(e.register), usize::from(e.first)).is_some())
            })
            .flatten();
        let target = match e.semantic {
            3 => 12,
            6 => 13,
            _ => 32 + i64::try_from(param.ok_or("direct: missing mesh parameter")?.0).expect("mesh output register"),
        };
        let exp = exports.vertex_exports.iter().find(|op| op.aux.imm == target).ok_or("direct: missing mesh output")?;
        if exp.aux.imm2 & 1 != 0 {
            return Err("direct: unsupported packed mesh export".into());
        }
        let mut values = Vec::new();
        for col in e.first..e.first + e.columns {
            let (channel, half) = match param {
                Some((_, layout)) => layout
                    .channel(u32::from(e.register), usize::from(col))
                    .ok_or("direct: missing mesh parameter channel")?,
                None => (usize::from(col), None),
            };
            if exp.aux.mask & (1 << channel) == 0 {
                return Err("direct: missing mesh output component".into());
            }
            let op = &exp.src[channel];
            if *op == exports.guarded_connectivity {
                return Err("direct: mesh output reads guarded connectivity".into());
            }
            l.check_raster_operand(op, &defined)?;
            let mut value = l.read(block, op)?;
            if let Some(high) = half {
                if high {
                    let shift = l.dx.i32(16);
                    value = l.bin(block, BinOp::LShr, value, shift);
                }
                value = l.half_to_float_bits(block, value);
            }
            if e.semantic == 3 {
                l.body.precise(value);
            }
            values.push(value);
        }
        attributes.push(values);
    }
    let mesh = raster.mesh.as_ref().expect("mesh launch");
    let block = write_mesh(
        &mut l,
        block,
        lane,
        mesh,
        &raster.outputs,
        LaneOutputs { vertices, primitives, connection, attributes },
    )?;
    l.body.push(block, Instruction::Return(None), None);
    ir::define(&mut l.dx, main, l.body);
    Ok(l.dx.finish_raster(main, &raster))
}

struct LaneOutputs {
    vertices: Value,
    primitives: Value,
    connection: Value,
    attributes: Vec<Vec<Value>>,
}

fn write_mesh(
    l: &mut Lowering,
    block: usize,
    lane: Value,
    mesh: &Mesh,
    outputs: &[Element],
    values: LaneOutputs,
) -> Result<usize, String> {
    let LaneOutputs { vertices, primitives, connection, attributes } = values;
    let (void, word, byte, float) = (l.dx.t.void, l.dx.t.i32, l.dx.t.i8, l.dx.t.f32);
    let zero = l.dx.i32(0);
    let counts = ["tb_vertices", "tb_primitives"].map(|name| Value::Global(l.dx.m.global_var(name, word, 3)));
    let first = l.compare(block, Predicate::Eq, lane, zero);
    let block = l.when(block, first, |l, b| {
        for (pointer, value) in counts.into_iter().zip([vertices, primitives]) {
            l.body.push(b, Instruction::Store(pointer, value, 3), None);
        }
        Ok(b)
    })?;
    l.barrier(block);
    let [group_vertices, group_primitives] =
        counts.map(|at| l.body.push(block, Instruction::Load(word, at, 3), Some(word)));
    let valid = [(group_vertices, mesh.vertices), (group_primitives, mesh.primitives)].map(|(n, limit)| {
        let max = l.dx.i32(u32::from(limit));
        let nonzero = l.compare(block, Predicate::Ne, n, zero);
        let fits = l.compare(block, Predicate::Ule, n, max);
        l.both(block, nonzero, fits)
    });
    let valid = l.both(block, valid[0], valid[1]);
    let group_vertices = l.select(block, valid, group_vertices, zero);
    let group_primitives = l.select(block, valid, group_primitives, zero);
    let allocate = l.dx.op("dx.op.setMeshOutputCounts", void, &[word, word], &[Attr::NoUnwind]);
    let call = l.dx.call(allocate, 168, &[group_vertices, group_primitives]);
    l.body.push(block, call, None);
    let emit = l.compare(block, Predicate::Ult, lane, group_primitives);
    let block = l.when(block, emit, |l, b| {
        let mask = l.dx.i32(1023);
        let mut cull = l.compare(b, Predicate::Slt, connection, zero);
        let indices = [0, 10, 20].map(|shift| {
            let shift = l.dx.i32(shift);
            let bits = l.bin(b, BinOp::LShr, connection, shift);
            let index = l.bin(b, BinOp::And, bits, mask);
            for limit in [vertices, group_vertices] {
                let invalid = l.compare(b, Predicate::Uge, index, limit);
                cull = l.either(b, cull, invalid);
            }
            index
        });
        let [first, second, third] = indices.map(|i| l.select(b, cull, zero, i));
        let emit = l.dx.op("dx.op.emitIndices", void, &[word, word, word, word], &[Attr::NoUnwind]);
        let call = l.dx.call(emit, 169, &[lane, first, second, third]);
        l.body.push(b, call, None);
        if !mesh.outputs.is_empty() {
            let at = l.dx.int(byte, 0);
            let flag = l.zext(b, cull);
            let store =
                l.dx.op("dx.op.storePrimitiveOutput.i32", void, &[word, word, byte, word, word], &[Attr::NoUnwind]);
            let call = l.dx.call(store, 172, &[zero, zero, at, flag, lane]);
            l.body.push(b, call, None);
        }
        Ok(b)
    })?;
    let emit = l.compare(block, Predicate::Ult, lane, group_vertices);
    l.when(block, emit, |l, b| {
        for (row, (e, values)) in (0..).zip(outputs.iter().zip(attributes)) {
            let (name, ty) = if e.component == 3 {
                ("dx.op.storeVertexOutput.f32", float)
            } else {
                ("dx.op.storeVertexOutput.i32", word)
            };
            let store = l.dx.op(name, void, &[word, word, byte, ty, word], &[Attr::NoUnwind]);
            let row = l.dx.i32(row);
            for (col, bits) in (0..).zip(values) {
                let at = l.dx.int(byte, col);
                let value = if e.component == 3 { l.as_float(b, bits) } else { bits };
                let call = l.dx.call(store, 171, &[row, zero, at, value, lane]);
                l.body.push(b, call, None);
            }
        }
        Ok(b)
    })
}
