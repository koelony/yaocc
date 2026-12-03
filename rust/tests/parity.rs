#![cfg(feature = "bundled")]

#[test]
fn matches_apple_silicon_in_both_directions() {
    let model = yaocc::Converter::bundled();
    let corpus = include_str!("arm64.tsv");
    assert!(corpus.lines().count() >= 500);
    for row in corpus.lines() {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields.len(), 3);
        assert_eq!(model.s2hk(fields[0]), fields[1], "s2hk {:?}", fields[0]);
        assert_eq!(model.hk2s(fields[0]), fields[2], "hk2s {:?}", fields[0]);
    }
}
