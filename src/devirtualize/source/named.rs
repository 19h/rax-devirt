/// Supply all inputs once, in any order. Keys are from INPUTS and OUTPUTS.
pub fn evaluate_named(
    inputs: &[(&str, u64)],
) -> Option<std::collections::BTreeMap<&'static str, u64>> {
    if inputs.len() != INPUTS.len() {
        return None;
    }

    let named: std::collections::BTreeMap<_, _> = inputs.iter().copied().collect();
    let mut values = Vec::with_capacity(INPUTS.len());

    for &(name, _) in INPUTS {
        values.push(*named.get(name)?);
    }

    let outputs = evaluate(&values)?;
    let names = OUTPUTS.iter().map(|&(name, _)| name);

    Some(names.zip(outputs).collect())
}
