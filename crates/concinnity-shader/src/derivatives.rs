//! The screen derivatives a compiled SPIR-V module takes, whichever function
//! or included helper they came from: the explicit `ddx`/`ddy`/`fwidth` forms
//! and the samples that pick their level from implicit ones.

// Words before the first instruction: magic, version, generator, bound, schema.
const HEADER_WORDS: usize = 5;

// The SPIR-V name of `opcode` when it reads a screen derivative.
fn derivative_name(opcode: u32) -> Option<&'static str> {
    Some(match opcode {
        87 => "OpImageSampleImplicitLod",
        89 => "OpImageSampleDrefImplicitLod",
        91 => "OpImageSampleProjImplicitLod",
        93 => "OpImageSampleProjDrefImplicitLod",
        105 => "OpImageQueryLod",
        207 => "OpDPdx",
        208 => "OpDPdy",
        209 => "OpFwidth",
        210 => "OpDPdxFine",
        211 => "OpDPdyFine",
        212 => "OpFwidthFine",
        213 => "OpDPdxCoarse",
        214 => "OpDPdyCoarse",
        215 => "OpFwidthCoarse",
        305 => "OpImageSparseSampleImplicitLod",
        307 => "OpImageSparseSampleDrefImplicitLod",
        309 => "OpImageSparseSampleProjImplicitLod",
        311 => "OpImageSparseSampleProjDrefImplicitLod",
        _ => return None,
    })
}

/// The name of every instruction in `spirv` that reads a screen derivative, in
/// module order, repeats included.
///
/// # Errors
///
/// Returns an error if `spirv` is not a whole SPIR-V module.
pub fn screen_derivatives(spirv: &[u8]) -> Result<Vec<&'static str>, String> {
    let words = crate::words(spirv)?;
    let mut rest = words
        .get(HEADER_WORDS..)
        .ok_or("hlsl: the SPIR-V module ends inside its header")?;
    let mut found = Vec::new();
    while let Some(&first) = rest.first() {
        let count = (first >> 16) as usize;
        if count == 0 || count > rest.len() {
            return Err(format!(
                "hlsl: a SPIR-V instruction of {count} words with {} left",
                rest.len()
            ));
        }
        found.extend(derivative_name(first & 0xFFFF));
        rest = &rest[count..];
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A module of `instructions`, each an opcode and its operand words.
    fn module(instructions: &[(u32, &[u32])]) -> Vec<u8> {
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 20, 0];
        for (opcode, operands) in instructions {
            let count = u32::try_from(operands.len() + 1).unwrap();
            words.push((count << 16) | opcode);
            words.extend_from_slice(operands);
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn every_derivative_is_named_in_order() {
        let spirv = module(&[
            (207, &[1, 2, 3]),
            (88, &[1, 3, 4, 5, 2, 6]),
            (87, &[1, 4, 4, 5]),
            (207, &[1, 5, 3]),
        ]);
        assert_eq!(
            screen_derivatives(&spirv),
            Ok(vec!["OpDPdx", "OpImageSampleImplicitLod", "OpDPdx"])
        );
    }

    #[test]
    fn an_operand_that_looks_like_a_derivative_is_not_one() {
        let spirv = module(&[(88, &[207, 87, 0x0004_00CF, 5, 2, 6])]);
        assert_eq!(screen_derivatives(&spirv), Ok(vec![]));
    }

    #[test]
    fn a_truncated_module_is_an_error() {
        let whole = module(&[(207, &[1, 2, 3])]);
        assert!(screen_derivatives(&whole[..whole.len() - 4]).is_err());
        assert!(screen_derivatives(&whole[..8]).is_err());
    }

    #[test]
    fn a_zero_length_instruction_is_an_error() {
        let mut spirv = module(&[]);
        assert_eq!(screen_derivatives(&spirv), Ok(vec![]));
        spirv.extend_from_slice(&0u32.to_le_bytes());
        assert!(screen_derivatives(&spirv).is_err());
    }
}
