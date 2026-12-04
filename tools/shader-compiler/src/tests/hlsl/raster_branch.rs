use super::*;

#[test]
fn a_loaded_word_joins_a_descriptor_field() {
    let mut live = BTreeMap::from([(Reg::S(1), Defined::Word)]);
    let skipped = BTreeMap::from([(Reg::S(1), Defined::Descriptor(1))]);
    let written = BTreeSet::from([Reg::S(1)]);
    merge_defs(&mut live, &skipped, &written, true);
    assert!(matches!(live.get(&Reg::S(1)), Some(Defined::Word)));
}
